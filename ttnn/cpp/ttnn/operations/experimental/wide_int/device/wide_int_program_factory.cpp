// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/wide_int/device/wide_int_program_factory.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/work_split.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

uint32_t wide_int_dtype_code(DataType dtype) {
    switch (dtype) {
        case DataType::INT64: return WideIntDtype::Int64;
        case DataType::UINT64: return WideIntDtype::UInt64;
        case DataType::INT32: return WideIntDtype::Int32;
        case DataType::UINT32: return WideIntDtype::UInt32;
        case DataType::UINT16: return WideIntDtype::UInt16;
        case DataType::UINT8: return WideIntDtype::UInt8;
        case DataType::INT8: return WideIntDtype::Int8;
        case DataType::FLOAT32: return WideIntDtype::Float32;
        case DataType::BFLOAT16: return WideIntDtype::BFloat16;
        default: TT_THROW("wide_int: unsupported dtype {}", dtype);
    }
}

uint32_t wide_int_dtype_bytes(DataType dtype) {
    switch (dtype) {
        case DataType::INT64:
        case DataType::UINT64: return 8;
        case DataType::INT32:
        case DataType::UINT32:
        case DataType::FLOAT32: return 4;
        case DataType::UINT16:
        case DataType::BFLOAT16: return 2;
        case DataType::UINT8:
        case DataType::INT8: return 1;
        default: TT_THROW("wide_int: unsupported dtype {}", dtype);
    }
}

namespace {

// Bytes of each input and output window held in L1: a multiple of 64 (DRAM reads into L1 need 64-byte
// aligned entries) and of every element size.
constexpr uint32_t kWindowBytes = 2048;

uint32_t last_dim(const ttnn::Shape& shape) { return shape.rank() == 0 ? 1 : shape[-1]; }

uint32_t div_up(uint32_t n, uint32_t d) { return n / d + (n % d != 0); }

constexpr uint32_t kLanes = 512;  // 64-bit lanes per tile
constexpr uint32_t kTileBytes = 8 * kLanes;

// An input that is a 64-bit tensor of the output's shape, read as it is: the reader copies its pages.
bool reads_as_is(const Tensor& t, const WideIntView& view, const ttnn::Shape& shape) {
    if (wide_int_dtype_bytes(t.dtype()) != 8 || t.logical_shape() != shape || view.offset != 0) {
        return false;
    }
    uint64_t stride = 1;
    for (int k = static_cast<int>(shape.rank()) - 1; k >= 0; --k) {
        if (shape[k] != 1 && view.strides[k] != stride) {
            return false;
        }
        stride *= shape[k];
    }
    return true;
}

}  // namespace

// The reader gathers the inputs into tiles of 64-bit lanes, the compute kernel runs the operation on the SFPU, the
// writer stores the lanes as the output dtype. A tile holds either several whole rows or a segment of one row.
ttnn::device_operation::ProgramArtifacts WideIntProgramFactory::create_program_artifacts(
    const WideIntParams& params, const WideIntInputs& tensor_args, Tensor& output) {
    std::vector<const Tensor*> inputs = {&tensor_args.a};
    if (tensor_args.b) {
        inputs.push_back(&*tensor_args.b);
    }
    if (tensor_args.c) {
        inputs.push_back(&*tensor_args.c);
    }
    const uint32_t nin = inputs.size();
    const auto& out_shape = params.output_shape;
    const uint32_t rank = std::max<uint32_t>(out_shape.rank(), 1);
    const uint32_t wo = last_dim(out_shape);
    const uint64_t volume = out_shape.rank() == 0 ? 1 : out_shape.volume();
    const uint32_t num_rows = wo == 0 ? 0 : static_cast<uint32_t>(volume / wo);

    const auto& out_mesh = output.mesh_tensor();
    auto* device = output.device();
    const auto grid = device->compute_with_storage_grid_size();

    // Spread long rows across idle cores. Split only on SFPU groups (32 lanes) and 64-byte
    // output boundaries so that even a staged byte write never overlaps another core's segment.
    const uint32_t grid_cores = grid.x * grid.y;
    const uint32_t cores_per_row = std::max(1u, grid_cores / std::max(num_rows, 1u));
    const uint32_t output_bytes = wide_int_dtype_bytes(params.output_dtype);
    const uint32_t group = std::max(32u, 64 / output_bytes);
    const uint32_t groups = div_up(wo, group * cores_per_row);
    const uint32_t segment = std::clamp(groups, 1u, kLanes / group) * group;
    const uint32_t segs = std::max(1u, div_up(wo, segment));

    // Pack short rows at 64-byte boundaries, aiming for four tiles per core to overlap I/O and compute.
    const uint32_t lane_stride = segs == 1 ? std::max(8u, div_up(wo, 8) * 8) : segment;
    const uint32_t rows_per_tile =
        segs == 1 ? std::clamp(div_up(num_rows, 4 * grid_cores), std::max(32u / lane_stride, 1u), kLanes / lane_stride)
                  : 1;
    const uint32_t num_tiles = div_up(num_rows, rows_per_tile) * segs;
    const auto [num_cores, all_cores, core_group_1, core_group_2, tiles_per_core_1, tiles_per_core_2] =
        tt::tt_metal::split_work_to_cores(grid, std::max<uint32_t>(num_tiles, 1));

    const KernelSpecName READER{"reader"}, COMPUTE{"compute"}, WRITER{"writer"};
    const std::vector<DFBSpecName> IN_DFB = {DFBSpecName{"in0"}, DFBSpecName{"in1"}, DFBSpecName{"in2"}};
    const std::vector<DFBSpecName> WIN_DFB = {DFBSpecName{"win0"}, DFBSpecName{"win1"}, DFBSpecName{"win2"}};
    const DFBSpecName OUT_DFB{"out"}, STAGE_DFB{"stage"};
    const std::vector<TensorParamName> IN_T = {TensorParamName{"a"}, TensorParamName{"b"}, TensorParamName{"c"}};
    const TensorParamName OUT_T{"output"};
    const std::string kernel_dir = "ttnn/cpp/ttnn/operations/experimental/wide_int/device/kernels/";

    Group<DataflowBufferSpec> dataflow_buffers;
    Group<TensorParameter> tensor_parameters;
    std::vector<DFBBinding> reader_dfbs, compute_dfbs, writer_dfbs;
    std::vector<TensorBinding> reader_tensors;
    KernelSpec::CompilerOptions reader_options{.opt_level = tt::tt_metal::KernelBuildOptLevel::O2};
    KernelSpec::CompilerOptions compute_options{.opt_level = tt::tt_metal::KernelBuildOptLevel::O3};
    KernelSpec::CompilerOptions writer_options{.opt_level = tt::tt_metal::KernelBuildOptLevel::O2};
    ComputeHardwareConfig compute_hw{.enable_32_bit_dest = true};

    std::map<std::string, uint32_t> plan = {
        {"op", static_cast<uint32_t>(params.op)},
        {"is_signed", params.is_signed ? 1u : 0u},
        {"wo", wo},
        {"lane_stride", lane_stride},
        {"rows_per_tile", rows_per_tile},
        {"segs", segs},
    };
    std::map<std::string, uint32_t> reader_ct = plan;
    reader_ct["rank"] = rank;
    reader_ct["window"] = kWindowBytes;
    std::vector<std::string> common_names = {"num_rows"};
    std::vector<std::pair<std::string, uint32_t>> common_values = {{"num_rows", num_rows}};
    for (uint32_t k = 0; k < kWideIntMaxRank; ++k) {
        const std::string name = "d" + std::to_string(k);
        common_names.push_back(name);
        common_values.emplace_back(name, k < out_shape.rank() ? out_shape[k] : 1);
    }
    const bool update = params.op == WideIntOp::UpdateSlice;
    for (uint32_t i = 0; i < 3; ++i) {
        const bool present = i < nin;
        const Tensor* t = present ? inputs[i] : nullptr;
        const WideIntView* view = present ? &params.views[i] : nullptr;
        const bool overlay = update && i > 0;
        const bool as_is = present && !overlay && reads_as_is(*t, *view, out_shape);
        const std::string n = std::to_string(i);
        reader_ct["e" + n] = present ? wide_int_dtype_code(t->dtype()) : 0;
        reader_ct["b" + n] = present ? wide_int_dtype_bytes(t->dtype()) : 8;
        reader_ct["w" + n] = present ? std::max<uint32_t>(last_dim(t->logical_shape()), 1) : 1;
        reader_ct["pa" + n] = present ? t->buffer()->aligned_page_size() : kWindowBytes;
        reader_ct["fast" + n] = as_is ? 1 : 0;
        TT_FATAL(!present || view->offset < (uint64_t{1} << 32), "wide_int: view offset out of range");
        common_names.push_back("o" + n);
        common_values.emplace_back("o" + n, present ? static_cast<uint32_t>(view->offset) : 0);
        for (uint32_t k = 0; k < kWideIntMaxRank; ++k) {
            uint64_t stride = present && k < view->strides.size() ? view->strides[k] : 0;
            if (update && i == 2 && k < rank) {
                // The index vector is dense. Its unused stride slots carry the update dimensions.
                stride = inputs[1]->logical_shape()[k];
            }
            TT_FATAL(stride < (uint64_t{1} << 32), "wide_int: view stride too large");
            const std::string name = "s" + n + "_" + std::to_string(k);
            common_names.push_back(name);
            common_values.emplace_back(name, static_cast<uint32_t>(stride));
        }
        if (!present) {
            continue;
        }
        if (!as_is) {
            reader_options.defines["HAS_WIN" + n] = "1";
            dataflow_buffers.push_back({.unique_id = WIN_DFB[i], .entry_size = kWindowBytes, .num_entries = 1});
            for (auto endpoint : {DFBEndpointType::PRODUCER, DFBEndpointType::CONSUMER}) {
                reader_dfbs.push_back(
                    DFBBinding{.dfb_spec_name = WIN_DFB[i], .accessor_name = "win" + n, .endpoint_type = endpoint});
            }
        }
        reader_tensors.push_back(
            TensorBinding{.tensor_parameter_name = IN_T[i], .accessor_name = i == 0 ? "a" : (i == 1 ? "b" : "c")});
        tensor_parameters.push_back(TensorParameter{.unique_id = IN_T[i], .spec = t->tensor_spec()});
        if (overlay) {
            reader_options.defines["UPDATE_SLICE"] = "1";
            continue;
        }
        if (i > 0) {
            reader_options.defines["HAS_IN" + n] = "1";
            compute_options.defines["HAS_IN" + n] = "1";
        }
        dataflow_buffers.push_back(
            {.unique_id = IN_DFB[i],
             .entry_size = kTileBytes,
             .num_entries = 2,
             .data_format_metadata = tt::DataFormat::Int32});
        reader_dfbs.push_back(DFBBinding{
            .dfb_spec_name = IN_DFB[i], .accessor_name = "in" + n, .endpoint_type = DFBEndpointType::PRODUCER});
        compute_dfbs.push_back(DFBBinding{
            .dfb_spec_name = IN_DFB[i], .accessor_name = "in" + n, .endpoint_type = DFBEndpointType::CONSUMER});
        compute_hw.unpack_modes[IN_DFB[i]] = tt::tt_metal::UnpackMode::UnpackToDest;
    }

    // Copies, slice updates and float64 bitcasts pass the reader's lanes directly to the writer.
    const bool compute_lanes = !update && params.op != WideIntOp::Copy && params.op != WideIntOp::BitcastToFloat64 &&
                               params.op != WideIntOp::Float64Bits;
    if (compute_lanes) {
        dataflow_buffers.push_back(
            {.unique_id = OUT_DFB,
             .entry_size = kTileBytes,
             .num_entries = 2,
             .data_format_metadata = tt::DataFormat::Int32});
        compute_dfbs.push_back(
            DFBBinding{.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER});
    }
    writer_dfbs.push_back(DFBBinding{
        .dfb_spec_name = compute_lanes ? OUT_DFB : IN_DFB[0],
        .accessor_name = "out",
        .endpoint_type = DFBEndpointType::CONSUMER});
    const bool direct = output_bytes == 8 && params.op != WideIntOp::BitcastToFloat64;
    if (!direct) {
        writer_options.defines["HAS_STAGE"] = "1";
        dataflow_buffers.push_back({.unique_id = STAGE_DFB, .entry_size = kTileBytes, .num_entries = 1});
        for (auto endpoint : {DFBEndpointType::PRODUCER, DFBEndpointType::CONSUMER}) {
            writer_dfbs.push_back(
                DFBBinding{.dfb_spec_name = STAGE_DFB, .accessor_name = "stage", .endpoint_type = endpoint});
        }
    }
    tensor_parameters.push_back(TensorParameter{.unique_id = OUT_T, .spec = out_mesh.tensor_spec()});
    std::map<std::string, uint32_t> writer_ct = plan;
    writer_ct["eo"] = wide_int_dtype_code(params.output_dtype);
    writer_ct["bo"] = output_bytes;
    writer_ct["pao"] = output.buffer()->aligned_page_size();

    auto to_args = [](const std::map<std::string, uint32_t>& m) {
        KernelSpec::CompileTimeArgs args;
        for (const auto& [name, value] : m) {
            args[name] = value;
        }
        return args;
    };
    KernelSpec reader{
        .unique_id = READER,
        .source = kernel_dir + "dataflow/reader_wide_int.cpp",
        .compiler_options = reader_options,
        .dfb_bindings = reader_dfbs,
        .tensor_bindings = reader_tensors,
        .compile_time_args = to_args(reader_ct),
        .runtime_arg_schema =
            {.runtime_arg_names = {"first_tile", "num_tiles"}, .common_runtime_arg_names = common_names},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = kernel_dir + "compute/wide_int.cpp",
        .compiler_options = compute_options,
        .dfb_bindings = compute_dfbs,
        .compile_time_args = to_args(plan),
        .runtime_arg_schema =
            {.runtime_arg_names = {"first_tile", "num_tiles"}, .common_runtime_arg_names = {"num_rows"}},
        .hw_config = compute_hw,
    };
    KernelSpec writer{
        .unique_id = WRITER,
        .source = kernel_dir + "dataflow/writer_wide_int.cpp",
        .compiler_options = writer_options,
        .dfb_bindings = writer_dfbs,
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUT_T, .accessor_name = "output"}},
        .compile_time_args = to_args(writer_ct),
        .runtime_arg_schema =
            {.runtime_arg_names = {"first_tile", "num_tiles"}, .common_runtime_arg_names = {"num_rows"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    KernelRunArgs reader_args{.kernel = READER}, compute_args{.kernel = COMPUTE}, writer_args{.kernel = WRITER};
    for (const auto& [name, value] : common_values) {
        reader_args.common_runtime_arg_values[name] = value;
    }
    writer_args.common_runtime_arg_values["num_rows"] = num_rows;
    compute_args.common_runtime_arg_values["num_rows"] = num_rows;
    const auto cores = tt::tt_metal::corerange_to_cores(all_cores, num_cores, /*row_wise=*/true);
    for (uint32_t i = 0, first = 0; i < num_cores; ++i) {
        const uint32_t count =
            num_tiles == 0 ? 0 : (core_group_1.contains(cores[i]) ? tiles_per_core_1 : tiles_per_core_2);
        AddRuntimeArgsForNode(reader_args.runtime_arg_values, cores[i], {{"first_tile", first}, {"num_tiles", count}});
        AddRuntimeArgsForNode(compute_args.runtime_arg_values, cores[i], {{"first_tile", first}, {"num_tiles", count}});
        AddRuntimeArgsForNode(writer_args.runtime_arg_values, cores[i], {{"first_tile", first}, {"num_tiles", count}});
        first += count;
    }

    ProgramSpec spec{
        .name = "wide_int",
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters = std::move(tensor_parameters),
    };
    ProgramRunArgs program_run_args;
    spec.kernels.push_back(std::move(reader));
    program_run_args.kernel_run_args.push_back(std::move(reader_args));
    if (compute_lanes) {
        spec.kernels.push_back(std::move(compute));
        program_run_args.kernel_run_args.push_back(std::move(compute_args));
    }
    spec.kernels.push_back(std::move(writer));
    program_run_args.kernel_run_args.push_back(std::move(writer_args));
    spec.work_units = {
        {.name = "main",
         .kernels = compute_lanes ? Group<KernelSpecName>{READER, COMPUTE, WRITER} : Group<KernelSpecName>{READER, WRITER},
         .target_nodes = all_cores}};
    for (uint32_t i = 0; i < nin; ++i) {
        program_run_args.tensor_args.emplace(IN_T[i], std::cref(inputs[i]->mesh_tensor()));
    }
    program_run_args.tensor_args.emplace(OUT_T, std::cref(out_mesh));
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(program_run_args)};
}

}  // namespace ttnn::experimental::prim
