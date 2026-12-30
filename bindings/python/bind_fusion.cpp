/******************************************************************************
 * Copyright (c) 2025 AISS Group at Harbin Institute of Technology. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ******************************************************************************/

#include <asnumpy/utils/device_memory_pool.hpp>
#include <asnumpy/utils/npu_array.hpp>
#include <acl/acl.h>
#include <cmath>
#include <cstdint>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

extern "C" int AsNumpyLaunchProgram(void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                    uint64_t, uint64_t, float, float, float, uint32_t);
extern "C" uint32_t AsNumpyMatrixWorkspace(uint32_t, uint32_t);
extern "C" int AsNumpyLaunchMatrixMean(void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t,
                                       uint64_t, uint64_t, float, float, float, uint32_t, float);
extern "C" bool AsNumpyColumnLayout(uint32_t, uint32_t);
extern "C" int AsNumpyOrderedNormalize(void*, void*, void*, uint32_t, uint32_t, float);
extern "C" int AsNumpyColumnNormalize(void*, void*, uint32_t, uint32_t, float);
extern "C" uint32_t AsNumpyNormWorkspace(uint32_t, uint32_t, uint32_t, uint32_t);
extern "C" int AsNumpySplitNormalize(void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float);
namespace {
bool SupportsArray(const NPUArray& x) {
    constexpr int64_t maxElements = 1LL << 28;
    if (!x.tensorPtr || !x.device_address() || x.aclDtype != ACL_FLOAT ||
        reinterpret_cast<uintptr_t>(x.device_address()) % 32 || x.shape.empty() || x.shape.size() != x.strides.size()) {
        return false;
    }
    int64_t stride = 1;
    for (size_t i = x.shape.size(); i-- > 0;) {
        if (x.strides[i] != stride || x.shape[i] < 1 || x.shape[i] > maxElements / stride) {
            return false;
        }
        stride *= x.shape[i];
    }
    return static_cast<size_t>(stride) == x.tensorSize;
}

bool Is910B() {
    const char* soc = aclrtGetSocName();
    return soc && std::string(soc).rfind("Ascend910B", 0) == 0;
}

// Return the exact shape only after all device and layout checks succeed.
// Never hold an array or a device address in the Python plan cache.
py::object FusionShape(const NPUArray& x) {
    if (!SupportsArray(x) || !Is910B())
        return py::none();
    py::tuple shape(x.shape.size());
    for (size_t i = 0; i < x.shape.size(); ++i)
        shape[i] = x.shape[i];
    return shape;
}

bool Broadcastable(const NPUArray& x, const NPUArray& v) {
    if (v.shape == x.shape)
        return true;
    return x.shape.size() == 2 && v.shape.back() == x.shape.back() &&
           (v.shape.size() == 1 || (v.shape.size() == 2 && v.shape[0] == 1));
}

py::object Finish(int rc, NPUArray&& result) {
    if (rc != 0) {
        throw std::runtime_error("Ascend C fusion failed: " + std::to_string(rc));
    }
    return py::cast(std::move(result));
}

// Each instruction names an opcode and two already-initialized registers.
// Validate the entire program here even when bypassing the Python graph planner.
py::object DispatchProgram(const NPUArray& x, const NPUArray& a, const NPUArray& b,
                           const std::vector<uint16_t>& instructions, std::vector<float> scalars, uint32_t reduce,
                           std::optional<float> matrixScale) {
    if (instructions.empty() || instructions.size() > 8 || scalars.size() > 3 || reduce > 2 ||
        (!matrixScale && reduce && x.shape.size() != 1) || !SupportsArray(x) || !SupportsArray(a) ||
        !SupportsArray(b) || !Broadcastable(x, a) || !Broadcastable(x, b) || !Is910B()) {
        return py::none();
    }
    if (matrixScale) {
        const auto last = instructions.back() & 15u;
        if (reduce > 1 || !std::isfinite(*matrixScale) || x.shape.size() != 2 || x.shape != a.shape ||
            x.shape != b.shape || x.shape[0] > 65536 || x.shape[1] > 2048 || (last != 4 && last != 5))
            return py::none();
    }
    uint64_t words[2] = {};
    uint32_t mask = 0;
    for (size_t i = 0; i < instructions.size(); ++i) {
        const uint32_t ins = instructions[i];
        if ((ins & 15u) > 8 || ins >= 4096)
            return py::none();
        for (unsigned shift : {4u, 8u}) {
            const uint32_t reg = (ins >> shift) & 15u;
            if (reg >= 6 + i || (reg >= 3 + scalars.size() && reg < 6))
                return py::none();
            mask |= 1u << reg;
        }
        words[i / 4] |= static_cast<uint64_t>(ins) << (16 * (i % 4));
    }
    scalars.resize(3);
    if (matrixScale) {
        NPUArray result(std::vector<int64_t>{1, 1}, ACL_FLOAT);
        // Partial sums are private aligned scratch, with no tensor descriptor.
        if (!SupportsArray(result))
            return py::none();
        std::optional<DeviceBuffer> parts;
        const size_t bytes = AsNumpyMatrixWorkspace(x.shape[0], x.shape[1]);
        if (bytes) {
            parts.emplace(asnumpy::DeviceMemoryPool::Allocate(bytes), bytes);
            if (!parts->data() || reinterpret_cast<uintptr_t>(parts->data()) % 32)
                return py::none();
        }
        const int rc =
            AsNumpyLaunchMatrixMean(x.device_address(), a.device_address(), b.device_address(), result.device_address(),
                                    parts ? parts->data() : nullptr, x.shape[0], x.shape[1], mask, instructions.size(),
                                    words[0], words[1], scalars[0], scalars[1], scalars[2], reduce, *matrixScale);
        return Finish(rc, std::move(result));
    }
    const uint32_t repeat = (x.shape != a.shape ? 1u : 0u) | (x.shape != b.shape ? 2u : 0u);
    const auto n = static_cast<uint32_t>(x.tensorSize);
    const auto width = repeat ? static_cast<uint32_t>(x.shape.back()) : n;
    NPUArray result(reduce ? std::vector<int64_t>{1} : x.shape, ACL_FLOAT);
    if (!SupportsArray(result))
        return py::none();
    // The default stream synchronizes before device storage leaves this scope.
    std::optional<NPUArray> parts;
    if (reduce) {
        parts.emplace(std::vector<int64_t>{32 * 8}, ACL_FLOAT);
        if (!SupportsArray(*parts))
            return py::none();
    }
    const int rc =
        AsNumpyLaunchProgram(x.device_address(), a.device_address(), b.device_address(), result.device_address(),
                             reduce ? parts->device_address() : nullptr, n, width, repeat, mask, instructions.size(),
                             words[0], words[1], scalars[0], scalars[1], scalars[2], reduce);
    return Finish(rc, std::move(result));
}

py::object RunProgram(const NPUArray& x, const NPUArray& a, const NPUArray& b,
                      const std::vector<uint16_t>& instructions, std::vector<float> scalars, uint32_t reduce) {
    return DispatchProgram(x, a, b, instructions, std::move(scalars), reduce, std::nullopt);
}

py::object MatrixMeanProgram(const NPUArray& x, const NPUArray& a, const NPUArray& b,
                             const std::vector<uint16_t>& instructions, std::vector<float> scalars, uint32_t root,
                             float scale) {
    return DispatchProgram(x, a, b, instructions, std::move(scalars), root, scale);
}

py::object ColumnNormalize(const NPUArray& x, float offset) {
    if (!SupportsArray(x) || x.shape.size() != 2 || !AsNumpyColumnLayout(x.shape[0], x.shape[1]) ||
        (offset != 0.0f && offset != 1.0f) || !Is910B())
        return py::none();
    NPUArray result(x.shape, ACL_FLOAT);
    if (!SupportsArray(result))
        return py::none();
    const int rc = AsNumpyColumnNormalize(x.device_address(), result.device_address(), x.shape[0], x.shape[1], offset);
    return Finish(rc, std::move(result));
}

py::object OrderedNormalize(const NPUArray& x, float offset, bool parallel) {
    if (!SupportsArray(x) || x.shape.size() != 2 || x.shape[0] < 2 || x.shape[0] > 65536 || x.shape[1] < 2 ||
        x.shape[1] > 4096 || (parallel && x.shape[1] > 64) || (offset != 0.0f && offset != 1.0f) || !Is910B())
        return py::none();
    NPUArray result(x.shape, ACL_FLOAT);
    if (!SupportsArray(result))
        return py::none();
    std::optional<DeviceBuffer> stats;
    if (parallel) {
        const size_t bytes = static_cast<size_t>(x.shape[1]) * 8 * sizeof(float);
        stats.emplace(asnumpy::DeviceMemoryPool::Allocate(bytes), bytes);
        if (!stats->data() || reinterpret_cast<uintptr_t>(stats->data()) % 32)
            return py::none();
    }
    const int rc = AsNumpyOrderedNormalize(x.device_address(), result.device_address(), stats ? stats->data() : nullptr,
                                           x.shape[0], x.shape[1], offset);
    return Finish(rc, std::move(result));
}

py::object SplitNormalize(const NPUArray& x, float offset, uint32_t height, uint32_t width) {
    if (!SupportsArray(x) || x.shape.size() != 2 || (offset != 0.0f && offset != 1.0f) || !Is910B())
        return py::none();
    const auto rows = static_cast<uint32_t>(x.shape[0]);
    const auto cols = static_cast<uint32_t>(x.shape[1]);
    const auto space = AsNumpyNormWorkspace(rows, cols, height, width);
    if (!space)
        return py::none();
    NPUArray result(x.shape, ACL_FLOAT);
    if (!SupportsArray(result))
        return py::none();
    std::optional<NPUArray> scratch;
    if (space > 1) {
        scratch.emplace(std::vector<int64_t>{space}, ACL_FLOAT);
        if (!SupportsArray(*scratch))
            return py::none();
    }
    const int rc =
        AsNumpySplitNormalize(x.device_address(), result.device_address(),
                              scratch ? scratch->device_address() : nullptr, space, rows, cols, height, width, offset);
    return Finish(rc, std::move(result));
}

// Keep the upload and the single-tile dispatch in one binding. The ordinary
// upload handles negative strides and non-contiguous host buffers as usual.
py::object NormalizeHostTile(const py::array& x, float offset, uint32_t height, uint32_t width) {
    if (x.ndim() != 2 || x.shape(0) < 2 || x.shape(0) > 512 || x.shape(1) < 1 || x.shape(1) > 4096 ||
        !x.dtype().is(py::dtype::of<float>()) || (offset != 0.0f && offset != 1.0f) ||
        AsNumpyNormWorkspace(x.shape(0), x.shape(1), height, width) != 1 || !Is910B()) {
        return py::none();
    }
    return SplitNormalize(NPUArray::FromNumpy(x), offset, height, width);
}

py::object FusedPair(const NPUArray& x, const NPUArray& a, const NPUArray& b, uint32_t mode) {
    if (mode > 1)
        return py::none();
    // r6 = x * a, r7 = r6 + b, or r6 = x - a, r7 = r6 / b.
    return RunProgram(x, a, b, mode ? std::vector<uint16_t>{0x101, 0x263} : std::vector<uint16_t>{0x102, 0x260}, {}, 0);
}
} // namespace

void bind_fusion(pybind11::module_& module) {
    module.def("_normalize_host_tile", &NormalizeHostTile, py::arg("x").noconvert(), py::arg("offset"),
               py::arg("height"), py::arg("width"));
    module.def("_ordered_normalize", &OrderedNormalize, py::arg("x"), py::arg("offset"), py::arg("parallel") = false);
    module.def("_split_normalize", &SplitNormalize);
    module.def("_split_workspace", &AsNumpyNormWorkspace);
    module.def("_column_normalize", &ColumnNormalize);
    module.def("_column_layout", &AsNumpyColumnLayout);
    module.def("_fused_pair", &FusedPair);
    module.def("_fusion_program", &RunProgram);
    module.def("_matrix_mean_program", &MatrixMeanProgram);
    module.def("_fusion_shape", &FusionShape);
    module.def("_fusion_supported", [](const NPUArray& x) { return SupportsArray(x) && Is910B(); });
}
