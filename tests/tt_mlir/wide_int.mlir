// RUN: ttmlir-opt %s -split-input-file -verify-diagnostics

%x = builtin.unrealized_conversion_cast to tensor<4xsi64>
%slice = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 1>, strides = array<i64: 2>}> : (tensor<4xsi64>) -> tensor<2xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<4xsi64>
%broadcast = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 3>, strides = array<i64: 0>}> : (tensor<4xsi64>) -> tensor<2xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<si64>
%scalar = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64>}> : (tensor<si64>) -> tensor<si64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<0xsi64>
%empty = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 1>}> : (tensor<0xsi64>) -> tensor<0xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<2x3xsi64>
%transpose = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 1, 3>}> : (tensor<2x3xsi64>) -> tensor<3x2xsi64>
// -----
%x, %update, %starts = builtin.unrealized_conversion_cast to tensor<4x5xui64>, tensor<2x3xui64>, tensor<2xi32>
%update_slice = "ttir.wide_int"(%x, %update, %starts) <{opcode = 42 : i32, is_signed = true, offsets = array<i64: 0, 0, 0>, strides = array<i64: 5, 1, 5, 1, 5, 1>}> : (tensor<4x5xui64>, tensor<2x3xui64>, tensor<2xi32>) -> tensor<4x5xui64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<4xsi64>
// expected-error @+1 {{invalid opcode or input count}}
%invalid_opcode = "ttir.wide_int"(%x) <{opcode = 6 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 1>}> : (tensor<4xsi64>) -> tensor<2xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<4xsi64>
// expected-error @+1 {{invalid opcode or input count}}
%wrong_arity = "ttir.wide_int"(%x) <{opcode = 10 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 1>}> : (tensor<4xsi64>) -> tensor<2xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<4xsi64>
// expected-error @+1 {{requires one offset per input}}
%missing_offset = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64>, strides = array<i64: 1>}> : (tensor<4xsi64>) -> tensor<2xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<4xsi64>
// expected-error @+1 {{requires one offset per input}}
%missing_stride = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64>}> : (tensor<4xsi64>) -> tensor<2xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<4xsi64>
// expected-error @+1 {{requires nonnegative offsets and strides}}
%negative_offset = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: -1>, strides = array<i64: 1>}> : (tensor<4xsi64>) -> tensor<2xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<4xsi64>
// expected-error @+1 {{requires nonnegative offsets and strides}}
%negative_stride = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: -1>}> : (tensor<4xsi64>) -> tensor<2xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<4xsi64>
// expected-error @+1 {{view exceeds input 0}}
%out_of_bounds = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 1>, strides = array<i64: 3>}> : (tensor<4xsi64>) -> tensor<2xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<4xsi64>
// expected-error @+1 {{view exceeds input 0}}
%overflowing_stride = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 9223372036854775807>}> : (tensor<4xsi64>) -> tensor<4xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<?xsi64>
// expected-error @+1 {{requires static inputs}}
%dynamic_input = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 1>}> : (tensor<?xsi64>) -> tensor<2xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<4xsi64>
// expected-error @+1 {{requires a static output}}
%dynamic_output = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 1>}> : (tensor<4xsi64>) -> tensor<?xsi64>
// -----
%x = builtin.unrealized_conversion_cast to tensor<4xsi64>
// expected-error @+1 {{requires a static output}}
%excess_rank = "ttir.wide_int"(%x) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 0, 0, 0, 0, 0, 0, 0, 0, 0>}> : (tensor<4xsi64>) -> tensor<1x1x1x1x1x1x1x1x1xsi64>
// -----
%x, %update, %starts = builtin.unrealized_conversion_cast to tensor<4x5xui64>, tensor<5x3xui64>, tensor<2xi32>
// expected-error @+1 {{update exceeds output shape}}
%oversized_update = "ttir.wide_int"(%x, %update, %starts) <{opcode = 42 : i32, is_signed = true, offsets = array<i64: 0, 0, 0>, strides = array<i64: 5, 1, 5, 1, 5, 1>}> : (tensor<4x5xui64>, tensor<5x3xui64>, tensor<2xi32>) -> tensor<4x5xui64>
// -----
%x, %update, %starts = builtin.unrealized_conversion_cast to tensor<4x5xui64>, tensor<2x3xui64>, tensor<1xi32>
// expected-error @+1 {{requires one start index}}
%wrong_start_count = "ttir.wide_int"(%x, %update, %starts) <{opcode = 42 : i32, is_signed = true, offsets = array<i64: 0, 0, 0>, strides = array<i64: 5, 1, 5, 1, 5, 1>}> : (tensor<4x5xui64>, tensor<2x3xui64>, tensor<1xi32>) -> tensor<4x5xui64>
