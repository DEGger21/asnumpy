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
#include <asnumpy/utils/status_handler.hpp>
#include <acl/acl.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

extern "C" int AsNumpyLaunchTile(void**, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const float*,
                                 uint32_t, uint32_t, const uint64_t*);
extern "C" int AsNumpyLaunchProgram(void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                    uint64_t, uint64_t, float, float, float, uint32_t, float);
extern "C" int AsNumpyVectorNormalize(void*, void*, void*, uint32_t, uint32_t);
extern "C" int AsNumpyRelativeMean(void*, void*, void*, uint32_t, float);
extern "C" int AsNumpyZenith(void*, void*, void*, void*, uint32_t);
extern "C" int AsNumpyInverseTrig(void*, void*, uint32_t, uint32_t);
extern "C" int AsNumpyRealPower(void*, void*, uint32_t);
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

// GIL-protected and shared by the compiled functions of one module. An
// outstanding ndarray (including its views) owns a second reference to a
// slot. Never overwrite a live result, even if that exhausts both slots.
class DownloadPool {
    struct Slot {
        void* data = nullptr;
        size_t bytes = 0;
        void Free() {
            if (data) {
                ACL_RT_CHECK(aclrtFreeHost(data), "aclrtFreeHost");
                data = nullptr;
                bytes = 0;
            }
        }
    };
    using Handle = std::shared_ptr<Slot>;
    std::array<Handle, 2> slots{};

  public:
    bool Busy() const {
        for (const auto& p : slots) {
            if (p && p.use_count() > 1)
                return true;
        }
        return false;
    }

    void Drain() {
        // Reject explicit teardown while NumPy still has a live view.
        // No ACL call is made by a late Python or static destructor.
        if (Busy())
            throw std::invalid_argument(
                "Release pinned NumPy arrays and their views before resetting or finalizing CANN");
        for (auto& p : slots) {
            if (p)
                p->Free();
            p.reset();
        }
    }

    py::object Download(const NPUArray& x) {
        if (!SupportsArray(x) || !x.dtype.is(py::dtype::of<float>()) || !Is910B())
            return py::none();
        const size_t bytes = x.tensorSize * sizeof(float);
        if (bytes < (1u << 18) || bytes > (1u << 22))
            return py::none();
        for (auto& p : slots) {
            if (p && p.use_count() != 1)
                continue;
            if (!p || p->bytes < bytes) {
                if (p)
                    p->Free();
                auto fresh = std::make_shared<Slot>();
                if (aclrtMallocHost(&fresh->data, bytes) != ACL_SUCCESS)
                    return py::none();
                fresh->bytes = bytes;
                p = std::move(fresh);
            }
            auto lease = std::make_unique<Handle>(p);
            py::capsule owner(lease.get(), [](void* ptr) { delete static_cast<Handle*>(ptr); });
            lease.release();
            py::array out(x.dtype, x.shape, {}, p->data, owner);
            ACL_RT_CHECK(aclrtMemcpy(p->data, bytes, x.device_address(), bytes, ACL_MEMCPY_DEVICE_TO_HOST),
                         "aclrtMemcpy");
            return out;
        }
        return py::none();
    }
};

DownloadPool& Downloads() {
    static DownloadPool pool;
    return pool;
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

// A call owns its uploads. Reuse identical Python objects only within this
// invocation, never by address across calls (NumPy inputs can be mutated).
struct DenseInput {
    std::vector<int64_t> shape;
    size_t tensorSize = 0;
    void* ptr = nullptr;
    void* device_address() const { return ptr; }
};

bool SupportsArray(const DenseInput& x) { return x.ptr && reinterpret_cast<uintptr_t>(x.ptr) % 32 == 0; }

struct Inputs {
    static constexpr size_t Limit = 5;
    static constexpr size_t MaxBytes = 64 * 1024 * 1024;
    static constexpr size_t PackBytes = 128 * 1024;
    DenseInput values[Limit];
    std::optional<DeviceBuffer> storage;

    bool Read(const py::tuple& args) {
        if (args.empty() || args.size() > Limit || !Is910B())
            return false;
        size_t offsets[Limit]{};
        const void* sources[Limit]{};
        size_t bytes = 0;
        size_t copies = 0;
        for (size_t i = 0; i < args.size(); ++i) {
            auto& v = values[i];
            if (py::isinstance<NPUArray>(args[i])) {
                const auto& input = args[i].cast<const NPUArray&>();
                if (!SupportsArray(input))
                    return false;
                v = {input.shape, input.tensorSize, input.device_address()};
                continue;
            }
            if (!py::isinstance<py::array>(args[i]))
                return false;
            auto a = py::reinterpret_borrow<py::array>(args[i]);
            if (!a.dtype().is(py::dtype::of<float>()) || !a.ndim() || !(a.flags() & py::array::c_style))
                return false;
            size_t size = 1;
            for (py::ssize_t j = 0; j < a.ndim(); ++j) {
                if (a.shape(j) <= 0 || static_cast<size_t>(a.shape(j)) > (1u << 28) / size)
                    return false;
                size *= a.shape(j);
                v.shape.push_back(a.shape(j));
            }
            v.tensorSize = size;
            size_t j = 0;
            while (j < i && args[j].ptr() != a.ptr())
                ++j;
            if (j < i) {
                offsets[i] = offsets[j];
                continue;
            }
            offsets[i] = bytes;
            bytes += (size * sizeof(float) + 31) & ~size_t(31);
            if (bytes > MaxBytes)
                return false;
            sources[i] = a.data();
            ++copies;
        }
        if (!bytes)
            return true;
        storage.emplace(asnumpy::DeviceMemoryPool::Allocate(bytes), bytes);
        auto* base = static_cast<uint8_t*>(storage->data());
        if (!base || reinterpret_cast<uintptr_t>(base) % 32)
            return false;
        // Small operands share one synchronous H2D transfer. Large ones
        // go straight to their slices without a second host-side copy.
        std::vector<uint8_t> packed;
        if (copies > 1 && bytes <= PackBytes)
            packed.resize(bytes);
        for (size_t i = 0; i < args.size(); ++i) {
            auto& v = values[i];
            if (v.ptr)
                continue;
            v.ptr = base + offsets[i];
            if (!sources[i])
                continue;
            const size_t length = v.tensorSize * sizeof(float);
            if (packed.empty()) {
                ACL_RT_CHECK(aclrtMemcpy(v.ptr, length, sources[i], length, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy");
            } else {
                std::memcpy(packed.data() + offsets[i], sources[i], length);
            }
        }
        if (!packed.empty())
            ACL_RT_CHECK(aclrtMemcpy(base, bytes, packed.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy");
        return true;
    }
};

template <typename Array> bool Broadcastable(const Array& x, const Array& v) {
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
template <typename Array>
py::object DispatchProgram(const Array& x, const Array& a, const Array& b, const std::vector<uint16_t>& instructions,
                           std::vector<float> scalars, uint32_t reduce, std::optional<float> matrixScale,
                           float finalScale = 1.0f) {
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
    // Exact register sequence: r6 = x - a, r7 = r6 / x, r8 = abs(r7).
    // Only one-tile FP32 vectors can finish the mean on the same core.
    if (reduce == 1 && n <= 2048 && instructions.size() == 3 && instructions[0] == 0x101 && instructions[1] == 0x063 &&
        instructions[2] == 0x774) {
        const int rc =
            AsNumpyRelativeMean(x.device_address(), a.device_address(), result.device_address(), n, finalScale);
        return Finish(rc, std::move(result));
    }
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
                             words[0], words[1], scalars[0], scalars[1], scalars[2], reduce, finalScale);
    return Finish(rc, std::move(result));
}

// Run a single group from guarded host operands without materializing
// temporary tensor descriptors. The same bytecode checks apply to both ABIs.
py::object UploadProgram(const py::tuple& args, const std::vector<uint16_t>& code, std::vector<float> scalars,
                         uint32_t reduce, std::optional<float> scale) {
    Inputs batch;
    if (args.size() > 3 || !batch.Read(args))
        return py::none();
    const auto* v = batch.values;
    return DispatchProgram(v[0], v[args.size() > 1 ? 1 : 0], v[args.size() > 2 ? 2 : 0], code, std::move(scalars),
                           reduce, scale);
}

// Apply the scalar only after the FP32 reduction and division.
py::object ScaledMean(const py::tuple& args, const std::vector<uint16_t>& code, std::vector<float> scalars,
                      float scale) {
    Inputs batch;
    if (args.size() > 3 || !std::isfinite(scale) || !batch.Read(args))
        return py::none();
    const auto* v = batch.values;
    return DispatchProgram(v[0], v[args.size() > 1 ? 1 : 0], v[args.size() > 2 ? 2 : 0], code, std::move(scalars), 1,
                           std::nullopt, scale);
}

py::object VectorNormalize(const py::object& input, bool stable) {
    Inputs batch;
    if (!batch.Read(py::make_tuple(input)))
        return py::none();
    const auto& x = batch.values[0];
    if (x.shape.size() != 1 || x.tensorSize > (1u << 20))
        return py::none();
    NPUArray out(x.shape, ACL_FLOAT);
    if (!SupportsArray(out))
        return py::none();
    std::optional<DeviceBuffer> workspace;
    const size_t parts = (x.tensorSize + 8191) / 8192;
    if (parts > 1) {
        const size_t bytes = parts * 16 * sizeof(float);
        workspace.emplace(asnumpy::DeviceMemoryPool::Allocate(bytes), bytes);
        if (!workspace->data() || reinterpret_cast<uintptr_t>(workspace->data()) % 32)
            return py::none();
    }
    const int rc = AsNumpyVectorNormalize(x.ptr, out.device_address(), workspace ? workspace->data() : nullptr,
                                          x.tensorSize, stable);
    return Finish(rc, std::move(out));
}

// The short sin/cos polynomials require |angle| <= 1 radian. This
// specialization only examines existing host operands, never a device
// buffer or cached extrema. Check every call, including reused addresses.
py::object Zenith(const py::tuple& args) {
    if (args.size() != 3)
        return py::none();
    for (const auto& item : args) {
        if (!py::isinstance<py::array>(item))
            return py::none();
        auto a = py::reinterpret_borrow<py::array>(item);
        if (!a.dtype().is(py::dtype::of<float>()) || !a.ndim() || !(a.flags() & py::array::c_style) || a.size() <= 0 ||
            a.size() > 65536)
            return py::none();
        const auto* bytes = static_cast<const uint8_t*>(a.data());
        for (py::ssize_t i = 0; i < a.size(); ++i) {
            float value;
            std::memcpy(&value, bytes + i * sizeof(float), sizeof(float));
            if (!(std::abs(value) <= 1.0f))
                return py::none();
        }
    }
    Inputs batch;
    if (!batch.Read(args))
        return py::none();
    const auto* v = batch.values;
    if (v[1].shape != v[0].shape || v[2].shape != v[0].shape)
        return py::none();
    NPUArray out(v[0].shape, ACL_FLOAT);
    if (!SupportsArray(out))
        return py::none();
    const int rc = AsNumpyZenith(v[0].ptr, v[1].ptr, v[2].ptr, out.device_address(), v[0].tensorSize);
    return Finish(rc, std::move(out));
}

py::object InverseTrig(const NPUArray& x, uint32_t mode) {
    if (mode > 2 || !SupportsArray(x) || !Is910B())
        return py::none();
    NPUArray out(x.shape, ACL_FLOAT);
    if (!SupportsArray(out))
        return py::none();
    int rc = AsNumpyInverseTrig(x.device_address(), out.device_address(), x.tensorSize, mode);
    return Finish(rc, std::move(out));
}

py::object RealPower(const py::object& value) {
    if (!Is910B())
        return py::none();
    if (py::isinstance<NPUArray>(value)) {
        const auto& input = value.cast<const NPUArray&>();
        if (!SupportsArray(input))
            return py::none();
        NPUArray out(input.shape, ACL_FLOAT);
        if (!SupportsArray(out))
            return py::none();
        const int rc = AsNumpyRealPower(input.device_address(), out.device_address(), input.tensorSize);
        return Finish(rc, std::move(out));
    }
    if (!py::isinstance<py::array>(value))
        return py::none();
    auto x = py::reinterpret_borrow<py::array>(value);
    if (!x.dtype().is(py::dtype::of<float>()) || !x.ndim() || !(x.flags() & py::array::c_style) || x.size() <= 0 ||
        x.size() > (1 << 24))
        return py::none();
    std::vector<int64_t> shape(x.shape(), x.shape() + x.ndim());
    NPUArray out(shape, ACL_FLOAT);
    if (!SupportsArray(out))
        return py::none();
    const size_t bytes = out.tensorSize * sizeof(float);
    ACL_RT_CHECK(aclrtMemcpy(out.device_address(), bytes, x.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy");
    const int rc = AsNumpyRealPower(out.device_address(), out.device_address(), out.tensorSize);
    return Finish(rc, std::move(out));
}

py::object VectorTile(const py::tuple& args, const std::vector<uint16_t>& code, std::vector<float> scalars,
                      uint32_t prefix) {
    Inputs batch;
    if (code.empty() || code.size() > 16 || scalars.size() > 4 || prefix >= code.size() || !batch.Read(args))
        return py::none();
    const auto& x = batch.values[0];
    void* ptrs[Inputs::Limit];
    uint32_t broadcast = 0;
    for (size_t i = 0; i < Inputs::Limit; ++i) {
        const auto& v = batch.values[i < args.size() ? i : 0];
        if (!Broadcastable(x, v))
            return py::none();
        if (v.shape != x.shape)
            broadcast |= 1u << i;
        ptrs[i] = v.ptr;
    }
    if (broadcast && x.shape.back() > 4096)
        return py::none();

    // Low registers hold arrays and constants. Prefix destinations must
    // be row invariant and remain live across all iterations of a core.
    const uint32_t count = scalars.size();
    const uint32_t arrays = (1u << args.size()) - 1;
    uint32_t reserved = (1u << (args.size() + count)) - 1;
    uint32_t invariant = broadcast | (reserved ^ arrays);
    uint32_t ready = reserved;
    uint64_t words[4]{};
    for (size_t i = 0; i < code.size(); ++i) {
        const uint32_t inst = code[i];
        const uint32_t src = (1u << ((inst >> 4) & 15)) | (1u << ((inst >> 8) & 15));
        const uint32_t dst = 1u << (inst >> 12);
        if ((inst & 15) > 8 || (src & ~ready) || (dst & (reserved | src)))
            return py::none();
        if (i < prefix) {
            if (!broadcast || (src & ~invariant))
                return py::none();
            invariant |= dst;
            reserved |= dst;
        }
        ready |= dst;
        words[i / 4] |= static_cast<uint64_t>(inst) << (16 * (i % 4));
    }
    NPUArray result(x.shape, ACL_FLOAT);
    if (!SupportsArray(result))
        return py::none();
    scalars.resize(4);
    const int rc = AsNumpyLaunchTile(ptrs, result.device_address(), x.tensorSize, x.shape.back(), broadcast,
                                     args.size(), count, scalars.data(), code.size(), prefix, words);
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

void DrainFusionDownloads() { Downloads().Drain(); }

void bind_fusion(pybind11::module_& module) {
    module.def("_fusion_download", [](const NPUArray& x) { return Downloads().Download(x); });
    module.def("_fusion_downloads_busy", [] { return Downloads().Busy(); });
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
    module.def("_upload_program", &UploadProgram);
    module.def("_vector_normalize", &VectorNormalize);
    module.def("_zenith", &Zenith);
    module.def("_inverse_trig", &InverseTrig, py::arg("x").noconvert(), py::arg("mode"));
    module.def("_real_power", &RealPower);
    module.def("_scaled_mean", &ScaledMean);
    module.def("_vector_tile", &VectorTile);
    module.def("_fusion_shape", &FusionShape);
    module.def("_fusion_supported", [](const NPUArray& x) { return SupportsArray(x) && Is910B(); });
}
