// RUN: ttmlir-opt %s -split-input-file -verify-diagnostics

func.func @slice(%arg0: tensor<4xsi64>) -> tensor<2xsi64> {
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 1>, strides = array<i64: 2>}> : (tensor<4xsi64>) -> tensor<2xsi64>
  return %0 : tensor<2xsi64>
}
// -----
func.func @broadcast(%arg0: tensor<4xsi64>) -> tensor<2xsi64> {
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 3>, strides = array<i64: 0>}> : (tensor<4xsi64>) -> tensor<2xsi64>
  return %0 : tensor<2xsi64>
}
// -----
func.func @scalar(%arg0: tensor<si64>) -> tensor<si64> {
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64>}> : (tensor<si64>) -> tensor<si64>
  return %0 : tensor<si64>
}
// -----
func.func @empty(%arg0: tensor<0xsi64>) -> tensor<0xsi64> {
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 1>}> : (tensor<0xsi64>) -> tensor<0xsi64>
  return %0 : tensor<0xsi64>
}
// -----
func.func @transpose(%arg0: tensor<2x3xsi64>) -> tensor<3x2xsi64> {
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 1, 3>}> : (tensor<2x3xsi64>) -> tensor<3x2xsi64>
  return %0 : tensor<3x2xsi64>
}
// -----
func.func @update_slice(%arg0: tensor<4x5xui64>, %arg1: tensor<2x3xui64>, %arg2: tensor<2xi32>) -> tensor<4x5xui64> {
  %0 = "ttir.wide_int"(%arg0, %arg1, %arg2) <{opcode = 42 : i32, is_signed = true, offsets = array<i64: 0, 0, 0>, strides = array<i64: 5, 1, 5, 1, 5, 1>}> : (tensor<4x5xui64>, tensor<2x3xui64>, tensor<2xi32>) -> tensor<4x5xui64>
  return %0 : tensor<4x5xui64>
}
// -----
func.func @invalid_opcode(%arg0: tensor<4xsi64>) -> tensor<2xsi64> {
  // expected-error @+1 {{invalid opcode or input count}}
  %0 = "ttir.wide_int"(%arg0) <{opcode = 6 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 1>}> : (tensor<4xsi64>) -> tensor<2xsi64>
  return %0 : tensor<2xsi64>
}
// -----
func.func @wrong_arity(%arg0: tensor<4xsi64>) -> tensor<2xsi64> {
  // expected-error @+1 {{invalid opcode or input count}}
  %0 = "ttir.wide_int"(%arg0) <{opcode = 10 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 1>}> : (tensor<4xsi64>) -> tensor<2xsi64>
  return %0 : tensor<2xsi64>
}
// -----
func.func @missing_offset(%arg0: tensor<4xsi64>) -> tensor<2xsi64> {
  // expected-error @+1 {{requires one offset per input}}
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64>, strides = array<i64: 1>}> : (tensor<4xsi64>) -> tensor<2xsi64>
  return %0 : tensor<2xsi64>
}
// -----
func.func @missing_stride(%arg0: tensor<4xsi64>) -> tensor<2xsi64> {
  // expected-error @+1 {{requires one offset per input}}
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64>}> : (tensor<4xsi64>) -> tensor<2xsi64>
  return %0 : tensor<2xsi64>
}
// -----
func.func @negative_offset(%arg0: tensor<4xsi64>) -> tensor<2xsi64> {
  // expected-error @+1 {{requires nonnegative offsets and strides}}
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: -1>, strides = array<i64: 1>}> : (tensor<4xsi64>) -> tensor<2xsi64>
  return %0 : tensor<2xsi64>
}
// -----
func.func @negative_stride(%arg0: tensor<4xsi64>) -> tensor<2xsi64> {
  // expected-error @+1 {{requires nonnegative offsets and strides}}
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: -1>}> : (tensor<4xsi64>) -> tensor<2xsi64>
  return %0 : tensor<2xsi64>
}
// -----
func.func @out_of_bounds(%arg0: tensor<4xsi64>) -> tensor<2xsi64> {
  // expected-error @+1 {{view exceeds input 0}}
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 1>, strides = array<i64: 3>}> : (tensor<4xsi64>) -> tensor<2xsi64>
  return %0 : tensor<2xsi64>
}
// -----
func.func @overflowing_stride(%arg0: tensor<4xsi64>) -> tensor<4xsi64> {
  // expected-error @+1 {{view exceeds input 0}}
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 9223372036854775807>}> : (tensor<4xsi64>) -> tensor<4xsi64>
  return %0 : tensor<4xsi64>
}
// -----
func.func @dynamic_input(%arg0: tensor<?xsi64>) -> tensor<2xsi64> {
  // expected-error @+1 {{requires static inputs}}
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 1>}> : (tensor<?xsi64>) -> tensor<2xsi64>
  return %0 : tensor<2xsi64>
}
// -----
func.func @dynamic_output(%arg0: tensor<4xsi64>) -> tensor<?xsi64> {
  // expected-error @+1 {{requires a static output}}
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 1>}> : (tensor<4xsi64>) -> tensor<?xsi64>
  return %0 : tensor<?xsi64>
}
// -----
func.func @excess_rank(%arg0: tensor<4xsi64>) -> tensor<1x1x1x1x1x1x1x1x1xsi64> {
  // expected-error @+1 {{requires a static output}}
  %0 = "ttir.wide_int"(%arg0) <{opcode = 0 : i32, is_signed = true, offsets = array<i64: 0>, strides = array<i64: 0, 0, 0, 0, 0, 0, 0, 0, 0>}> : (tensor<4xsi64>) -> tensor<1x1x1x1x1x1x1x1x1xsi64>
  return %0 : tensor<1x1x1x1x1x1x1x1x1xsi64>
}
// -----
func.func @oversized_update(%arg0: tensor<4x5xui64>, %arg1: tensor<5x3xui64>, %arg2: tensor<2xi32>) -> tensor<4x5xui64> {
  // expected-error @+1 {{update exceeds output shape}}
  %0 = "ttir.wide_int"(%arg0, %arg1, %arg2) <{opcode = 42 : i32, is_signed = true, offsets = array<i64: 0, 0, 0>, strides = array<i64: 5, 1, 5, 1, 5, 1>}> : (tensor<4x5xui64>, tensor<5x3xui64>, tensor<2xi32>) -> tensor<4x5xui64>
  return %0 : tensor<4x5xui64>
}
// -----
func.func @wrong_start_count(%arg0: tensor<4x5xui64>, %arg1: tensor<2x3xui64>, %arg2: tensor<1xi32>) -> tensor<4x5xui64> {
  // expected-error @+1 {{requires one start index}}
  %0 = "ttir.wide_int"(%arg0, %arg1, %arg2) <{opcode = 42 : i32, is_signed = true, offsets = array<i64: 0, 0, 0>, strides = array<i64: 5, 1, 5, 1, 5, 1>}> : (tensor<4x5xui64>, tensor<2x3xui64>, tensor<1xi32>) -> tensor<4x5xui64>
  return %0 : tensor<4x5xui64>
}
