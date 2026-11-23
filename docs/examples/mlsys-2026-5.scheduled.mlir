module attributes {sched.fast_memory = 30000 : i64, sched.native_granularity = array<i64: 128, 128>, sched.slow_memory_bandwidth = 15 : i64} {
  func.func @dag(%arg0: tensor<1024x128xf32> {sched.tensor_id = 0 : i64}, %arg1: tensor<128x512xf32> {sched.tensor_id = 1 : i64}, %arg2: tensor<512x128xf32> {sched.tensor_id = 2 : i64}, %arg3: tensor<128x512xf32> {sched.tensor_id = 3 : i64}, %arg4: tensor<512x128xf32> {sched.tensor_id = 4 : i64}, %arg5: tensor<128x512xf32> {sched.tensor_id = 5 : i64}, %arg6: tensor<512x128xf32> {sched.tensor_id = 6 : i64}, %arg7: tensor<128x128xf32> {sched.tensor_id = 7 : i64}, %arg8: tensor<128x128xf32> {sched.tensor_id = 8 : i64}, %arg9: tensor<128x128xf32> {sched.tensor_id = 9 : i64}) -> tensor<1024x128xf32> {
    %0 = sched.group -> tensor<1024x512xf32> {
      %7 = sched.matmul %arg0, %arg1 {base_cost = 1000 : i64, op_id = 0 : i64, out_id = 10 : i64} : tensor<1024x128xf32>, tensor<128x512xf32> -> tensor<1024x512xf32>
      sched.yield %7 : tensor<1024x512xf32>
    } {granularity = array<i64: 112, 64, 128>, traversal = array<i64: 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 76, 71, 66, 61, 56, 51, 46, 41, 36, 31, 26, 21, 16, 11, 6, 1, 2, 7, 12, 17, 22, 27, 32, 37, 42, 47, 52, 57, 62, 67, 72, 77, 78, 73, 68, 63, 58, 53, 48, 43, 38, 33, 28, 23, 18, 13, 8, 3, 4, 9, 14, 19, 24, 29, 34, 39, 44, 49, 54, 59, 64, 69, 74, 79>}
    %1 = sched.group -> tensor<1024x128xf32> {
      %7 = sched.pointwise %0 {base_cost = 200 : i64, op_id = 1 : i64, out_id = 11 : i64} : tensor<1024x512xf32> -> tensor<1024x512xf32>
      %8 = sched.matmul %7, %arg2 {base_cost = 1000 : i64, op_id = 2 : i64, out_id = 12 : i64} : tensor<1024x512xf32>, tensor<512x128xf32> -> tensor<1024x128xf32>
      sched.yield %8 : tensor<1024x128xf32>
    } {granularity = array<i64: 128, 96, 96>}
    %2 = sched.group -> tensor<1024x512xf32> {
      %7 = sched.matmul %arg0, %arg3 {base_cost = 1000 : i64, op_id = 5 : i64, out_id = 15 : i64} : tensor<1024x128xf32>, tensor<128x512xf32> -> tensor<1024x512xf32>
      sched.yield %7 : tensor<1024x512xf32>
    } {granularity = array<i64: 112, 64, 128>, traversal = array<i64: 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 76, 71, 66, 61, 56, 51, 46, 41, 36, 31, 26, 21, 16, 11, 6, 1, 2, 7, 12, 17, 22, 27, 32, 37, 42, 47, 52, 57, 62, 67, 72, 77, 78, 73, 68, 63, 58, 53, 48, 43, 38, 33, 28, 23, 18, 13, 8, 3, 4, 9, 14, 19, 24, 29, 34, 39, 44, 49, 54, 59, 64, 69, 74, 79>}
    %3 = sched.group -> tensor<1024x128xf32> {
      %7 = sched.pointwise %2 {base_cost = 200 : i64, op_id = 6 : i64, out_id = 16 : i64} : tensor<1024x512xf32> -> tensor<1024x512xf32>
      %8 = sched.matmul %7, %arg4 {base_cost = 1000 : i64, op_id = 7 : i64, out_id = 17 : i64} : tensor<1024x512xf32>, tensor<512x128xf32> -> tensor<1024x128xf32>
      sched.yield %8 : tensor<1024x128xf32>
    } {granularity = array<i64: 128, 96, 96>}
    %4 = sched.group -> tensor<1024x512xf32> {
      %7 = sched.matmul %arg0, %arg5 {base_cost = 1000 : i64, op_id = 10 : i64, out_id = 20 : i64} : tensor<1024x128xf32>, tensor<128x512xf32> -> tensor<1024x512xf32>
      sched.yield %7 : tensor<1024x512xf32>
    } {granularity = array<i64: 112, 64, 128>, traversal = array<i64: 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 76, 71, 66, 61, 56, 51, 46, 41, 36, 31, 26, 21, 16, 11, 6, 1, 2, 7, 12, 17, 22, 27, 32, 37, 42, 47, 52, 57, 62, 67, 72, 77, 78, 73, 68, 63, 58, 53, 48, 43, 38, 33, 28, 23, 18, 13, 8, 3, 4, 9, 14, 19, 24, 29, 34, 39, 44, 49, 54, 59, 64, 69, 74, 79>}
    %5 = sched.group -> tensor<1024x128xf32> {
      %7 = sched.pointwise %4 {base_cost = 200 : i64, op_id = 11 : i64, out_id = 21 : i64} : tensor<1024x512xf32> -> tensor<1024x512xf32>
      %8 = sched.matmul %7, %arg6 {base_cost = 1000 : i64, op_id = 12 : i64, out_id = 22 : i64} : tensor<1024x512xf32>, tensor<512x128xf32> -> tensor<1024x128xf32>
      sched.yield %8 : tensor<1024x128xf32>
    } {granularity = array<i64: 128, 96, 96>}
    %6 = sched.group -> tensor<1024x128xf32> {
      %7 = sched.matmul %arg0, %arg7 {base_cost = 500 : i64, op_id = 3 : i64, out_id = 13 : i64} : tensor<1024x128xf32>, tensor<128x128xf32> -> tensor<1024x128xf32>
      %8 = sched.pointwise %1, %7 {base_cost = 200 : i64, op_id = 4 : i64, out_id = 14 : i64} : tensor<1024x128xf32>, tensor<1024x128xf32> -> tensor<1024x128xf32>
      %9 = sched.matmul %arg0, %arg8 {base_cost = 500 : i64, op_id = 8 : i64, out_id = 18 : i64} : tensor<1024x128xf32>, tensor<128x128xf32> -> tensor<1024x128xf32>
      %10 = sched.pointwise %3, %9 {base_cost = 200 : i64, op_id = 9 : i64, out_id = 19 : i64} : tensor<1024x128xf32>, tensor<1024x128xf32> -> tensor<1024x128xf32>
      %11 = sched.matmul %arg0, %arg9 {base_cost = 500 : i64, op_id = 13 : i64, out_id = 23 : i64} : tensor<1024x128xf32>, tensor<128x128xf32> -> tensor<1024x128xf32>
      %12 = sched.pointwise %5, %11 {base_cost = 200 : i64, op_id = 14 : i64, out_id = 24 : i64} : tensor<1024x128xf32>, tensor<1024x128xf32> -> tensor<1024x128xf32>
      %13 = sched.pointwise %8, %10 {base_cost = 100 : i64, op_id = 15 : i64, out_id = 25 : i64} : tensor<1024x128xf32>, tensor<1024x128xf32> -> tensor<1024x128xf32>
      %14 = sched.pointwise %13, %12 {base_cost = 100 : i64, op_id = 16 : i64, out_id = 26 : i64} : tensor<1024x128xf32>, tensor<1024x128xf32> -> tensor<1024x128xf32>
      %15 = sched.pointwise %14, %arg0 {base_cost = 100 : i64, op_id = 17 : i64, out_id = 27 : i64} : tensor<1024x128xf32>, tensor<1024x128xf32> -> tensor<1024x128xf32>
      %16 = sched.pointwise %15 {base_cost = 200 : i64, op_id = 18 : i64, out_id = 28 : i64} : tensor<1024x128xf32> -> tensor<1024x128xf32>
      sched.yield %16 : tensor<1024x128xf32>
    } {granularity = array<i64: 32, 128, 96>, traversal = array<i64: 0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12, 16, 17, 18, 19, 23, 22, 21, 20, 24, 25, 26, 27, 31, 30, 29, 28>}
    return %6 : tensor<1024x128xf32>
  }
}
