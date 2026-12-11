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
        case DataType::INT64: return 0;
        case DataType::UINT64: return 1;
        case DataType::INT32: return 2;
        case DataType::UINT32: return 3;
        case DataType::UINT16: return 4;
        case DataType::UINT8: return 5;
        case DataType::INT8: return 6;
        case DataType::FLOAT32: return 7;
        case DataType::BFLOAT16: return 8;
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

}  // namespace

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
    const auto [num_cores, all_cores, core_group_1, core_group_2, rows_per_core_1, rows_per_core_2] =
        tt::tt_metal::split_work_to_cores(grid, std::max<uint32_t>(num_rows, 1));

    const KernelSpecName KERNEL{"wide_int"};
    const std::vector<DFBSpecName> IN_DFB = {DFBSpecName{"in0"}, DFBSpecName{"in1"}, DFBSpecName{"in2"}};
    const DFBSpecName OUT_DFB{"out"};
    const std::vector<TensorParamName> IN_T = {TensorParamName{"a"}, TensorParamName{"b"}, TensorParamName{"c"}};
    const TensorParamName OUT_T{"output"};

    Group<DataflowBufferSpec> dataflow_buffers;
    std::vector<DFBBinding> dfb_bindings;
    std::vector<TensorBinding> tensor_bindings;
    Group<TensorParameter> tensor_parameters;
    KernelSpec::CompilerOptions options{.opt_level = tt::tt_metal::KernelBuildOptLevel::O2};
    std::map<std::string, uint32_t> ct;
    ct["op"] = static_cast<uint32_t>(params.op);
    ct["nin"] = nin;
    ct["rank"] = rank;
    ct["is_signed"] = params.is_signed ? 1 : 0;
    ct["window"] = kWindowBytes;
    ct["eo"] = wide_int_dtype_code(params.output_dtype);
    ct["bo"] = wide_int_dtype_bytes(params.output_dtype);
    ct["wo"] = wo;
    ct["pao"] = output.buffer()->aligned_page_size();
    std::vector<std::string> common_names;
    std::vector<std::pair<std::string, uint32_t>> common_values;
    for (uint32_t k = 0; k < kWideIntMaxRank; ++k) {
        const uint32_t dim = k < out_shape.rank() ? out_shape[k] : 1;
        common_names.push_back("d" + std::to_string(k));
        common_values.emplace_back("d" + std::to_string(k), dim);
    }
    for (uint32_t i = 0; i < 3; ++i) {
        const bool present = i < nin;
        const Tensor* t = present ? inputs[i] : nullptr;
        ct["e" + std::to_string(i)] = present ? wide_int_dtype_code(t->dtype()) : 0;
        ct["b" + std::to_string(i)] = present ? wide_int_dtype_bytes(t->dtype()) : 8;
        ct["w" + std::to_string(i)] = present ? std::max<uint32_t>(last_dim(t->logical_shape()), 1) : 1;
        ct["pa" + std::to_string(i)] = present ? t->buffer()->aligned_page_size() : kWindowBytes;
        const WideIntView* view = present ? &params.views[i] : nullptr;
        // Offsets are element indices mod 2^32; a negative one (two's complement) starts before the input.
        TT_FATAL(
            !present || view->offset < (uint64_t{1} << 32) || view->offset >= ~uint64_t{0} - (uint64_t{1} << 32),
            "wide_int: view offset out of range");
        common_names.push_back("o" + std::to_string(i));
        common_values.emplace_back("o" + std::to_string(i), present ? static_cast<uint32_t>(view->offset) : 0);
        for (uint32_t k = 0; k < kWideIntMaxRank; ++k) {
            uint64_t stride = 0;
            if (present && k < view->strides.size()) {
                stride = view->strides[k];
            }
            TT_FATAL(stride < (uint64_t{1} << 32), "wide_int: view stride too large");
            const std::string name = "s" + std::to_string(i) + "_" + std::to_string(k);
            common_names.push_back(name);
            common_values.emplace_back(name, static_cast<uint32_t>(stride));
        }
        if (present) {
            options.defines["HAS_IN" + std::to_string(i)] = "1";
            dataflow_buffers.push_back({.unique_id = IN_DFB[i], .entry_size = kWindowBytes, .num_entries = 1});
            const std::string acc = "in" + std::to_string(i);
            dfb_bindings.push_back(
                DFBBinding{.dfb_spec_name = IN_DFB[i], .accessor_name = acc, .endpoint_type = DFBEndpointType::PRODUCER});
            dfb_bindings.push_back(
                DFBBinding{.dfb_spec_name = IN_DFB[i], .accessor_name = acc, .endpoint_type = DFBEndpointType::CONSUMER});
            const std::string tname = i == 0 ? "a" : (i == 1 ? "b" : "c");
            tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = IN_T[i], .accessor_name = tname});
            tensor_parameters.push_back(TensorParameter{.unique_id = IN_T[i], .spec = t->tensor_spec()});
        }
    }
    dataflow_buffers.push_back({.unique_id = OUT_DFB, .entry_size = kWindowBytes, .num_entries = 1});
    dfb_bindings.push_back(
        DFBBinding{.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER});
    dfb_bindings.push_back(
        DFBBinding{.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER});
    tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = OUT_T, .accessor_name = "output"});
    tensor_parameters.push_back(TensorParameter{.unique_id = OUT_T, .spec = out_mesh.tensor_spec()});

    KernelSpec kernel{
        .unique_id = KERNEL,
        .source = std::string("ttnn/cpp/ttnn/operations/experimental/wide_int/device/kernels/dataflow/wide_int.cpp"),
        .compiler_options = options,
        .dfb_bindings = dfb_bindings,
        .tensor_bindings = tensor_bindings,
        .compile_time_args = {},
        .runtime_arg_schema =
            {.runtime_arg_names = {"first_row", "num_rows"}, .common_runtime_arg_names = common_names},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    for (const auto& [name, value] : ct) {
        kernel.compile_time_args[name] = value;
    }
    KernelRunArgs run_args{.kernel = KERNEL};
    for (const auto& [name, value] : common_values) {
        run_args.common_runtime_arg_values[name] = value;
    }
    const auto cores = tt::tt_metal::corerange_to_cores(all_cores, num_cores, /*row_wise=*/true);
    for (uint32_t i = 0, first = 0; i < num_cores; ++i) {
        uint32_t count = core_group_1.contains(cores[i]) ? rows_per_core_1 : rows_per_core_2;
        if (num_rows == 0) {
            count = 0;
        }
        AddRuntimeArgsForNode(run_args.runtime_arg_values, cores[i], {{"first_row", first}, {"num_rows", count}});
        first += count;
    }

    ProgramSpec spec{
        .name = "wide_int",
        .kernels = {std::move(kernel)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = {{.name = "main", .kernels = {KERNEL}, .target_nodes = all_cores}},
    };

    ProgramRunArgs program_run_args;
    program_run_args.kernel_run_args.push_back(std::move(run_args));
    for (uint32_t i = 0; i < nin; ++i) {
        program_run_args.tensor_args.emplace(IN_T[i], std::cref(inputs[i]->mesh_tensor()));
    }
    program_run_args.tensor_args.emplace(OUT_T, std::cref(out_mesh));
    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec), .run_params = std::move(program_run_args)};
}

}  // namespace ttnn::experimental::prim
