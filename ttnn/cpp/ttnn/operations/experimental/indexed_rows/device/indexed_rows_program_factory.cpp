// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/indexed_rows/device/indexed_rows_program_factory.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/work_split.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/indexed_rows/device/indexed_rows_device_operation.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

namespace {

constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/experimental/indexed_rows/device/kernels/dataflow/";

// DFB entries hold DRAM pages, whose reads need the L1 address to share the
// page's alignment (64 bytes on Blackhole), so entries are 64-byte multiples.
constexpr uint32_t kEntryAlign = 64;
uint32_t align_entry(uint32_t bytes) { return (bytes + kEntryAlign - 1) / kEntryAlign * kEntryAlign; }

std::string comma_list(const ttsl::SmallVector<uint32_t>& values) {
    std::string out;
    for (uint32_t v : values) {
        if (!out.empty()) {
            out += ',';
        }
        out += std::to_string(v);
    }
    return out;
}

// Element kinds of kernels/indexed_rows_common.hpp.
uint32_t elem_kind(tt::tt_metal::DataType dtype) {
    using tt::tt_metal::DataType;
    switch (dtype) {
        case DataType::FLOAT32: return 1;
        case DataType::BFLOAT16: return 2;
        case DataType::FLOAT16: return 3;
        case DataType::INT32: return 4;
        case DataType::UINT32: return 5;
        case DataType::UINT16: return 7;
        case DataType::INT8: return 8;
        case DataType::UINT8: return 9;
        default: return 0;
    }
}

// The geometry both programs share: pages move in chunks of up to 64 KiB (a
// column window is one chunk), `group` chunks at a time; index pages are read
// `index_batch` positions at a time (one read per component).
struct Geometry {
    IndexedRowsTable table;
    uint32_t Bi, M, K;
    uint32_t elem_bytes, page_bytes, chunk_bytes, entry_bytes, group;
    uint32_t index_batch;         // positions per streamed chunk
    uint32_t index_stride_bytes;  // one component's part of an index chunk, with slack
    uint32_t index_entry_bytes;   // a chunk of index positions: K components
    uint32_t source_entry_bytes;  // a chunk of column-mode source, with slack
    uint32_t pages;               // table pages per batch
    uint32_t transfers_per_item;  // rows_gather reads per position (see its reader)
    KernelSpec::CompileTimeArgs compile_time_args;
    KernelSpec::CompilerOptions compiler_options;
};

Geometry geometry(const IndexedRowsParams& params, const IndexedRowsInputs& in) {
    Geometry g;
    g.table = indexed_rows_table(params, in.table);
    const auto& index_shape = in.indices.logical_shape();
    g.Bi = index_shape[0];
    g.K = params.sizes.size();
    g.M = index_shape[2];
    g.elem_bytes = in.table.element_size();
    g.page_bytes = g.table.R * g.elem_bytes;
    g.pages = g.table.N * g.table.S;
    constexpr uint32_t kMaxChunk = 64 * 1024;
    g.chunk_bytes = std::min(g.page_bytes, kMaxChunk);
    g.transfers_per_item = params.column ? indexed_rows_window(params)
                                         : indexed_rows_window(params) * g.table.S *
                                               ((g.page_bytes + g.chunk_bytes - 1) / g.chunk_bytes);
    // A column window lands at its source offset within a 64-byte granule and
    // is moved to its destination offset, so its entry has a granule of slack.
    const uint32_t column_entry = params.column ? g.table.column_window * g.elem_bytes + kEntryAlign : 0;
    g.entry_bytes = align_entry(std::max(g.chunk_bytes, column_entry));
    g.group = std::clamp<uint32_t>((256 * 1024) / g.entry_bytes, 1, 16);
    // Index positions (and, in column mode, their source) stream in chunks of
    // up to 16 KiB of indices and 64 KiB of source.
    const uint32_t index_bytes = g.K * sizeof(uint32_t);  // per position
    const uint32_t source_per_position = params.column ? indexed_rows_window(params) * g.table.column_window * g.elem_bytes : 0;
    g.index_batch = std::max<uint32_t>(1, (16 * 1024) / index_bytes);
    if (source_per_position > 0) {
        g.index_batch = std::clamp<uint32_t>((64 * 1024) / source_per_position, 1, g.index_batch);
    }
    g.index_batch = std::min<uint32_t>(g.index_batch, std::max<uint32_t>(g.M, 1));
    g.index_stride_bytes = align_entry(g.index_batch * sizeof(uint32_t) + kEntryAlign);
    g.index_entry_bytes = g.K * g.index_stride_bytes;
    g.source_entry_bytes = align_entry(std::max<uint32_t>(g.index_batch * source_per_position, 1) + kEntryAlign);

    const uint32_t row_components = g.K - (params.column ? 1 : 0);
    ttsl::SmallVector<uint32_t> strides(g.K, 0);
    uint32_t stride = 1;
    for (uint32_t k = row_components; k-- > 0;) {
        strides[k] = stride;
        stride *= params.sizes[k];
    }
    g.compiler_options.defines = {
        {"ROWS_SIZES", comma_list(params.sizes)},
        {"ROWS_WINDOWS", comma_list(params.windows)},
        {"ROWS_STRIDES", comma_list(strides)},
    };
    g.compile_time_args = {
        {"num_components", g.K},
        {"column", static_cast<uint32_t>(params.column)},
        {"index_unsigned", static_cast<uint32_t>(in.indices.dtype() == tt::tt_metal::DataType::UINT32)},
        {"fill_oob", static_cast<uint32_t>(params.fill_out_of_bounds)},
        {"index_shared", static_cast<uint32_t>(g.Bi == 1)},
        {"window", indexed_rows_window(params)},
        {"positions", g.M},
        {"rows_per_batch", g.table.N},
        {"pages_per_row", g.table.S},
        {"page_bytes", g.page_bytes},
        {"chunk_bytes", g.chunk_bytes},
        {"index_stride", g.index_stride_bytes / static_cast<uint32_t>(sizeof(uint32_t))},
        {"group", g.group},
        {"index_batch", g.index_batch},
        {"batch", 0u},  // rows_scatter: rows DFB entries
        {"elem_kind", elem_kind(in.table.dtype())},
        {"elem_bytes", g.elem_bytes},
        {"reduce", static_cast<uint32_t>(params.reduce)},
    };
    return g;
}

// Assigns `count` of `work` items, from `first`, to each core, evenly: either
// a contiguous range [first, first + count), or with `interleaved` every
// `num_cores`-th item first, first + num_cores, ...
struct Split {
    uint32_t num_cores;
    CoreRangeSet all_cores;
    std::vector<std::pair<CoreCoord, std::pair<uint32_t, uint32_t>>> ranges;
    uint32_t stride = 1;  // between a core's items
};

Split split(const tt::tt_metal::distributed::MeshDevice& device, uint32_t work, bool interleaved = false) {
    const auto grid = device.compute_with_storage_grid_size();
    const auto [num_cores, all_cores, core_group_1, core_group_2, per_core_1, per_core_2] =
        tt::tt_metal::split_work_to_cores(grid, work);
    Split s{.num_cores = num_cores, .all_cores = all_cores, .stride = interleaved ? num_cores : 1};
    const auto cores = tt::tt_metal::corerange_to_cores(all_cores, num_cores, /*row_wise=*/false);
    uint32_t first = 0;
    for (uint32_t i = 0; i < cores.size(); ++i) {
        const uint32_t count = interleaved ? (work - i + num_cores - 1) / num_cores
                               : core_group_1.contains(cores[i]) ? per_core_1
                                                                 : per_core_2;
        s.ranges.emplace_back(cores[i], std::make_pair(first, count));
        first += interleaved ? 1 : count;
    }
    return s;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts RowsGatherProgramFactory::create_program_artifacts(
    const IndexedRowsParams& params, const IndexedRowsInputs& in, std::vector<Tensor>& outputs) {
    const auto& table = in.table.mesh_tensor();
    const auto& indices = in.indices.mesh_tensor();
    const auto& output = outputs.at(0).mesh_tensor();
    const auto& device = table.device();
    const Geometry g = geometry(params, in);

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName ROWS_DFB{"rows"};
    const DFBSpecName INDEX_DFB{"index"};
    const TensorParamName TABLE{"table"};
    const TensorParamName INDICES{"indices"};
    const TensorParamName OUTPUT{"output"};

    Group<DataflowBufferSpec> dataflow_buffers = {
        {.unique_id = ROWS_DFB, .entry_size = g.entry_bytes, .num_entries = 2 * g.group},
        {.unique_id = INDEX_DFB, .entry_size = g.index_entry_bytes, .num_entries = 1},
    };

    KernelSpec reader{
        .unique_id = READER,
        .source = std::string(kKernelDir) + "rows_gather_reader.cpp",
        .compiler_options = g.compiler_options,
        .dfb_bindings =
            {
                DFBBinding{.dfb_spec_name = ROWS_DFB, .accessor_name = "rows", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{.dfb_spec_name = INDEX_DFB, .accessor_name = "index", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{.dfb_spec_name = INDEX_DFB, .accessor_name = "index", .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = TABLE, .accessor_name = "table"},
                TensorBinding{.tensor_parameter_name = INDICES, .accessor_name = "indices"},
            },
        .compile_time_args = g.compile_time_args,
        .runtime_arg_schema = {.runtime_arg_names = {"first_transfer", "num_transfers"}},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    KernelSpec writer{
        .unique_id = WRITER,
        .source = std::string(kKernelDir) + "rows_gather_writer.cpp",
        .compiler_options = g.compiler_options,
        .dfb_bindings =
            {
                DFBBinding{.dfb_spec_name = ROWS_DFB, .accessor_name = "rows", .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args = g.compile_time_args,
        .runtime_arg_schema = {.runtime_arg_names = {"first_transfer", "num_transfers"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    // Cores take ranges of the transfers rather than of the positions: a position of a row of many small
    // pages (a [slots, 2560, 9] row-major state) would otherwise be read by one core, 16 pages at a time.
    const Split s = split(device, g.table.B * g.M * g.transfers_per_item);
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (const auto& [core, range] : s.ranges) {
        for (auto* run_args : {&reader_run_args, &writer_run_args}) {
            AddRuntimeArgsForNode(
                run_args->runtime_arg_values, core, {{"first_transfer", range.first}, {"num_transfers", range.second}});
        }
    }

    ProgramSpec spec{
        .name = "rows_gather",
        .kernels = {std::move(reader), std::move(writer)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = TABLE, .spec = table.tensor_spec()},
                TensorParameter{.unique_id = INDICES, .spec = indices.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
            },
        .work_units = {{.name = "main", .kernels = {READER, WRITER}, .target_nodes = s.all_cores}},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.tensor_args = {{TABLE, table}, {INDICES, indices}, {OUTPUT, output}};
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ttnn::device_operation::ProgramArtifacts RowsScatterProgramFactory::create_program_artifacts(
    const IndexedRowsParams& params, const IndexedRowsInputs& in, std::vector<Tensor>& outputs) {
    const auto& table = in.table.mesh_tensor();
    const auto& indices = in.indices.mesh_tensor();
    const auto& source = in.source->mesh_tensor();
    const auto& output = outputs.at(0).mesh_tensor();
    const auto& device = table.device();
    Geometry g = geometry(params, in);

    // Owned pages stream through L1 in batches of up to `batch` chunks (as
    // many as fit 512 KiB); each batch takes the updates that land in it and
    // goes out once. The reader fills the batch `group` chunks at a time, so
    // the batch is a multiple of the group: a partial group at the end of the
    // buffer would wait for space the writer only frees after the full batch.
    //
    // A core applies the updates to its pages one by one, and a reduction
    // combines in software (the data movement cores have no FPU): 110 us for
    // a 2048-wide BF16 row. For a reduction the pages are dealt out to the
    // cores in turn, so that updates to nearby rows spread over the cores: the
    // gradient of a token embedding sums text tokens, whose most common ids
    // are close together, into one row each, and a contiguous range of rows
    // per core gave one core most of them (238 ms instead of 4 ms for 2048
    // tokens). An overwrite, a copy, keeps contiguous ranges, which scan only
    // the indices of their own batches.
    const Split s = split(device, g.table.B * g.pages, /*interleaved=*/params.reduce != RowsReduce::None);
    // A column window wider than a chunk (a 248320-wide FP32 row into a flat
    // [1, 1, 993280] table, as torch_tpu's view inverse writes logits back)
    // goes in pieces: the writer applies a window chunk by chunk anyway, so its
    // table entries hold chunks and its source streams a piece at a time.
    const uint32_t column_bytes =
        params.column ? indexed_rows_window(params) * g.table.column_window * g.elem_bytes : 0;
    const bool source_pieces = column_bytes > g.chunk_bytes;
    if (source_pieces) {
        g.entry_bytes = align_entry(g.chunk_bytes);
        g.source_entry_bytes = align_entry(g.chunk_bytes + kEntryAlign);
    }
    g.compile_time_args["source_pieces"] = static_cast<uint32_t>(source_pieces);
    g.compile_time_args["page_stride"] = s.stride;
    constexpr uint32_t kBatchBudget = 512 * 1024;
    uint32_t batch = std::max<uint32_t>(1, kBatchBudget / g.entry_bytes);
    const uint32_t group = std::min(g.group, batch);
    batch -= batch % group;
    g.compile_time_args["batch"] = batch;
    g.compile_time_args["group"] = group;

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName ROWS_DFB{"rows"};
    const DFBSpecName INDEX_DFB{"index"};
    const DFBSpecName STREAM_DFB{"stream"};
    const DFBSpecName SCRATCH_DFB{"scratch"};
    const TensorParamName TABLE{"table"};
    const TensorParamName INDICES{"indices"};
    const TensorParamName SOURCE{"source"};
    const TensorParamName OUTPUT{"output"};

    Group<DataflowBufferSpec> dataflow_buffers = {
        {.unique_id = ROWS_DFB, .entry_size = g.entry_bytes, .num_entries = batch},
        {.unique_id = INDEX_DFB, .entry_size = g.index_entry_bytes, .num_entries = 1},
        {.unique_id = STREAM_DFB, .entry_size = g.source_entry_bytes, .num_entries = 1},
        {.unique_id = SCRATCH_DFB, .entry_size = g.entry_bytes, .num_entries = 1},
    };

    KernelSpec reader{
        .unique_id = READER,
        .source = std::string(kKernelDir) + "rows_scatter_reader.cpp",
        .compiler_options = g.compiler_options,
        .dfb_bindings =
            {
                DFBBinding{.dfb_spec_name = ROWS_DFB, .accessor_name = "rows", .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = TABLE, .accessor_name = "table"}},
        .compile_time_args = g.compile_time_args,
        .runtime_arg_schema = {.runtime_arg_names = {"first_page", "num_pages"}},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    KernelSpec writer{
        .unique_id = WRITER,
        .source = std::string(kKernelDir) + "rows_scatter_writer.cpp",
        .compiler_options = g.compiler_options,
        .dfb_bindings =
            {
                DFBBinding{.dfb_spec_name = ROWS_DFB, .accessor_name = "rows", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{.dfb_spec_name = INDEX_DFB, .accessor_name = "index", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{.dfb_spec_name = INDEX_DFB, .accessor_name = "index", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = STREAM_DFB, .accessor_name = "stream", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = STREAM_DFB, .accessor_name = "stream", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = SCRATCH_DFB, .accessor_name = "scratch", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = SCRATCH_DFB, .accessor_name = "scratch", .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = INDICES, .accessor_name = "indices"},
                TensorBinding{.tensor_parameter_name = SOURCE, .accessor_name = "source"},
                TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
            },
        .compile_time_args = g.compile_time_args,
        .runtime_arg_schema = {.runtime_arg_names = {"first_page", "num_pages"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (const auto& [core, range] : s.ranges) {
        for (auto* run_args : {&reader_run_args, &writer_run_args}) {
            AddRuntimeArgsForNode(
                run_args->runtime_arg_values, core, {{"first_page", range.first}, {"num_pages", range.second}});
        }
    }

    ProgramSpec spec{
        .name = "rows_scatter",
        .kernels = {std::move(reader), std::move(writer)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = TABLE, .spec = table.tensor_spec()},
                TensorParameter{.unique_id = INDICES, .spec = indices.tensor_spec()},
                TensorParameter{.unique_id = SOURCE, .spec = source.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
            },
        .work_units = {{.name = "main", .kernels = {READER, WRITER}, .target_nodes = s.all_cores}},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.tensor_args = {{TABLE, table}, {INDICES, indices}, {SOURCE, source}, {OUTPUT, output}};
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}


ttnn::device_operation::ProgramArtifacts RowsPutBanksProgramFactory::create_program_artifacts(
    const IndexedRowsParams& params, const IndexedRowsInputs& in, std::vector<Tensor>& outputs) {
    const auto& indices = in.indices.mesh_tensor();
    const auto& source = in.source->mesh_tensor();
    const auto& output = outputs.at(0).mesh_tensor();
    const auto& device = output.device();
    Geometry g = geometry(params, in);

    // Each bank holds a row's S / num_banks pages as one block, copied in
    // chunks of up to 16 KiB; the units (bank, chunk) of a row are dealt out to
    // the cores, each taking its units of every row (see rows_put_banks.cpp).
    const uint32_t num_banks = outputs.at(0).device()->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    const uint32_t aligned_page = outputs.at(0).buffer()->aligned_page_size();
    const uint32_t block_pages = g.table.S / num_banks;
    const uint32_t chunk_pages = std::clamp<uint32_t>((16 * 1024) / aligned_page, 1, block_pages);
    const uint32_t units = num_banks * ((block_pages + chunk_pages - 1) / chunk_pages);
    const Split s = split(device, units);
    g.compile_time_args["batches"] = g.table.B;
    g.compile_time_args["num_banks"] = num_banks;
    g.compile_time_args["aligned_page"] = aligned_page;
    g.compile_time_args["chunk_pages"] = chunk_pages;

    const KernelSpecName PUT{"put"};
    const DFBSpecName INDEX_DFB{"index"};
    const DFBSpecName CHUNK_DFB{"chunk"};
    const TensorParamName INDICES{"indices"};
    const TensorParamName SOURCE{"source"};
    const TensorParamName OUTPUT{"output"};

    Group<DataflowBufferSpec> dataflow_buffers = {
        {.unique_id = INDEX_DFB, .entry_size = g.index_entry_bytes, .num_entries = 1},
        {.unique_id = CHUNK_DFB, .entry_size = chunk_pages * aligned_page, .num_entries = 1},
    };
    KernelSpec put{
        .unique_id = PUT,
        .source = std::string(kKernelDir) + "rows_put_banks.cpp",
        .compiler_options = g.compiler_options,
        .dfb_bindings =
            {
                DFBBinding{.dfb_spec_name = INDEX_DFB, .accessor_name = "index", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{.dfb_spec_name = INDEX_DFB, .accessor_name = "index", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{.dfb_spec_name = CHUNK_DFB, .accessor_name = "chunk", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{.dfb_spec_name = CHUNK_DFB, .accessor_name = "chunk", .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = INDICES, .accessor_name = "indices"},
                TensorBinding{.tensor_parameter_name = SOURCE, .accessor_name = "source"},
                TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
            },
        .compile_time_args = g.compile_time_args,
        .runtime_arg_schema = {.runtime_arg_names = {"first_unit", "num_units"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    KernelRunArgs put_run_args{.kernel = PUT};
    for (const auto& [core, range] : s.ranges) {
        AddRuntimeArgsForNode(
            put_run_args.runtime_arg_values, core, {{"first_unit", range.first}, {"num_units", range.second}});
    }

    ProgramSpec spec{
        .name = "rows_put_banks",
        .kernels = {std::move(put)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INDICES, .spec = indices.tensor_spec()},
                TensorParameter{.unique_id = SOURCE, .spec = source.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
            },
        .work_units = {{.name = "main", .kernels = {PUT}, .target_nodes = s.all_cores}},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(put_run_args));
    run_args.tensor_args = {{INDICES, indices}, {SOURCE, source}, {OUTPUT, output}};
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim
