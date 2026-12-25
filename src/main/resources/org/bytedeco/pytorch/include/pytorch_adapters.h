#include <c10/util/string_view.h>

class JavaCPP_hidden StringViewAdapter final {
    public:
        // Use size_t directly instead of type alias to avoid JavaCPP cast issues with "::"
        using SizeT = typename std::basic_string<char>::size_type;
        StringViewAdapter(const c10::c10_string_view &sv) : ptr(sv.data()), size(sv.size()), std_sv(sv.data(), sv.size()), svRef(std_sv) {}
        StringViewAdapter(      c10::c10_string_view &sv) : ptr(sv.data()), size(sv.size()), std_sv(sv.data(), sv.size()), svRef(std_sv) {}
        StringViewAdapter(const unsigned char *p, size_t s, void *o) : ptr((const char *) p), size(s > 0 ? s : strlen(ptr)), std_sv(ptr, size), svRef(std_sv) { }
        StringViewAdapter(      unsigned char *p, size_t s, void *o) : ptr((const char *) p), size(s > 0 ? s : strlen(ptr)), std_sv(ptr, size), svRef(std_sv) { }
        StringViewAdapter(const   signed char *p, size_t s, void *o) : ptr((const char *) p), size(s > 0 ? s : strlen(ptr)), std_sv(ptr, size), svRef(std_sv) { }
        StringViewAdapter(        signed char *p, size_t s, void *o) : ptr((const char *) p), size(s > 0 ? s : strlen(ptr)), std_sv(ptr, size), svRef(std_sv) { }
        StringViewAdapter(const          char *p, size_t s, void *o) : ptr(               p), size(s > 0 ? s : strlen(ptr)), std_sv(ptr, size), svRef(std_sv) { }
        StringViewAdapter(               char *p, size_t s, void *o) : ptr((const char *) p), size(s > 0 ? s : strlen(ptr)), std_sv(ptr, size), svRef(std_sv) { }
        static void deallocate(void *owner) { }
        operator signed char *() { return (signed char *) ptr; }
        operator const char *() { return ptr; }
        operator c10::string_view&() { return svRef; }
        operator c10::string_view*() { return &svRef; }
        const char *ptr;
        size_t size;
        std::string_view std_sv;
        c10::string_view &svRef;
        void *owner = NULL;
};

template<class T, class NullType = c10::detail::intrusive_target_default_null_type<T>> class IntrusivePtrAdapter {
    public:
    typedef c10::intrusive_ptr<T,NullType> I;
    IntrusivePtrAdapter(const T* ptr, size_t size, void* owner) : ptr((T*)ptr), size(size), owner(owner),
            intrusivePtr2(owner != NULL && owner != ptr ? *(I*)owner : I::unsafe_steal_from_new((T*)ptr)), intrusivePtr(intrusivePtr2) { }
    IntrusivePtrAdapter(const I& intrusivePtr) : ptr(0), size(0), owner(0), intrusivePtr2(intrusivePtr), intrusivePtr(intrusivePtr2) { }
    IntrusivePtrAdapter(      I& intrusivePtr) : ptr(0), size(0), owner(0), intrusivePtr(intrusivePtr) { }
    IntrusivePtrAdapter(const I* intrusivePtr) : ptr(0), size(0), owner(0), intrusivePtr(*(I*)intrusivePtr) { }
    IntrusivePtrAdapter(c10::weak_intrusive_ptr<T> wp) : ptr(0), size(0), owner(0), intrusivePtr2(wp.lock()), intrusivePtr(intrusivePtr2) { }
    void assign(T* ptr, size_t size, void* owner) {
        this->ptr = ptr; this->size = size; this->owner = owner;
        this->intrusivePtr = owner != NULL && owner != ptr ? *(I*)owner : I::unsafe_steal_from_new((T*)ptr);
    }
    static void deallocate(void* owner) { delete (I*)owner; }
    operator T*() {
        ptr = intrusivePtr.get();
        if (owner == NULL || owner == ptr) { owner = new I(intrusivePtr); }
        return ptr;
    }
    operator T&() {
        ptr = intrusivePtr.get();
        if (owner == NULL || owner == ptr) { owner = new I(intrusivePtr); }
        return *ptr;
    }
    operator std::optional<I>() { return std::optional(intrusivePtr); }
    operator I&() { return intrusivePtr; }
    operator I*() { return &intrusivePtr; }
    T* ptr; size_t size; void* owner; I intrusivePtr2; I& intrusivePtr;
};

template<class T> class WeakPtrAdapter {
    public:
    typedef std::shared_ptr<T> S;
    typedef std::weak_ptr<T> W;
    WeakPtrAdapter(const T* ptr, size_t size, void* owner) : ptr((T*)ptr), size(size), owner(owner),
            sharedPtr2(owner != NULL && owner != ptr ? *(S*)owner : S((T*)ptr)), sharedPtr(sharedPtr2) { }
    WeakPtrAdapter(const W& weakPtr) : ptr(0), size(0), owner(0), sharedPtr2(weakPtr.lock()), sharedPtr(sharedPtr2) { }
    WeakPtrAdapter(      W& weakPtr) : ptr(0), size(0), owner(0), sharedPtr2(weakPtr.lock()), sharedPtr(sharedPtr2) { }
    WeakPtrAdapter(const W* weakPtr) : ptr(0), size(0), owner(0), sharedPtr2((*weakPtr).lock()), sharedPtr(sharedPtr2) { }
    void assign(T* ptr, size_t size, void* owner) {
        this->ptr = ptr; this->size = size; this->owner = owner;
        this->sharedPtr = owner != NULL && owner != ptr ? *(S*)owner : S((T*)ptr);
    }
    static void deallocate(void* owner) { delete (S*)owner; }
    operator typename std::remove_const<T>::type*() {
        ptr = sharedPtr.get();
        if (owner == NULL || owner == ptr) { owner = new S(sharedPtr);; }
        return (typename std::remove_const<T>::type*)ptr;;
    }
    operator W() { return W(sharedPtr); }
    T* ptr; size_t size; void* owner; S sharedPtr2; S& sharedPtr;
};

// ============================================================================
// Multi-dimensional at::tensor() support (2D..6D, 70 explicit functions)
// Naming: tensor_md_<D>d_<Type>       = no TensorOptions
//          tensor_md_<D>d_<Type>_opt   = with TensorOptions
// Full inline bodies live here so JNI can call them without a separate .cpp.
// Java wrappers (tensor(T[][]...)) are injected via Info.javaText from
// multi_dim_tensor_java.txt (see buildMultiDimTensorInfo in presets/torch.java).
// Each javaText block includes the native declaration + public overload
// (javaText replaces the whole function emission).
// IMPORTANT: always pass TensorOptions().dtype(kX) — empty TensorOptions{}
// does NOT infer dtype from ArrayRef element type (defaults to float).
// Regenerate with: python3 scripts/gen_multi_dim_tensor.py
// ============================================================================
namespace at {
namespace detail {

inline Tensor tensor_md_2d_uint8(const std::vector<std::vector<uint8_t> >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).reshape({d0, d1});
}

inline Tensor tensor_md_2d_uint8_opt(const std::vector<std::vector<uint8_t> >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kByte);
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).to(opts).reshape({d0, d1});
}

inline Tensor tensor_md_2d_int16(const std::vector<std::vector<int16_t> >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<int16_t> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kShort)).reshape({d0, d1});
}

inline Tensor tensor_md_2d_int16_opt(const std::vector<std::vector<int16_t> >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<int16_t> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kShort);
    return at::tensor(flat, TensorOptions().dtype(at::kShort)).to(opts).reshape({d0, d1});
}

inline Tensor tensor_md_2d_int32(const std::vector<std::vector<int32_t> >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<int32_t> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kInt)).reshape({d0, d1});
}

inline Tensor tensor_md_2d_int32_opt(const std::vector<std::vector<int32_t> >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<int32_t> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kInt);
    return at::tensor(flat, TensorOptions().dtype(at::kInt)).to(opts).reshape({d0, d1});
}

inline Tensor tensor_md_2d_int64(const std::vector<std::vector<int64_t> >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<int64_t> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kLong)).reshape({d0, d1});
}

inline Tensor tensor_md_2d_int64_opt(const std::vector<std::vector<int64_t> >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<int64_t> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kLong);
    return at::tensor(flat, TensorOptions().dtype(at::kLong)).to(opts).reshape({d0, d1});
}

inline Tensor tensor_md_2d_float(const std::vector<std::vector<float> >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<float> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kFloat)).reshape({d0, d1});
}

inline Tensor tensor_md_2d_float_opt(const std::vector<std::vector<float> >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<float> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kFloat);
    return at::tensor(flat, TensorOptions().dtype(at::kFloat)).to(opts).reshape({d0, d1});
}

inline Tensor tensor_md_2d_double(const std::vector<std::vector<double> >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<double> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kDouble)).reshape({d0, d1});
}

inline Tensor tensor_md_2d_double_opt(const std::vector<std::vector<double> >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<double> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kDouble);
    return at::tensor(flat, TensorOptions().dtype(at::kDouble)).to(opts).reshape({d0, d1});
}

inline Tensor tensor_md_2d_bool(const std::vector<std::vector<bool> >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).to(at::kBool).reshape({d0, d1});
}

inline Tensor tensor_md_2d_bool_opt(const std::vector<std::vector<bool> >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1);
    for (const auto& r : values) for (auto v : r) flat.push_back(v ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
    TensorOptions opts = options;
    if (!opts.has_dtype()) { opts = opts.dtype(at::kBool); }
    return at::tensor(flat, TensorOptions(opts).dtype(at::kByte)).to(opts).reshape({d0, d1});
}

inline Tensor tensor_md_3d_uint8(const std::vector<std::vector<std::vector<uint8_t> > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_uint8_opt(const std::vector<std::vector<std::vector<uint8_t> > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kByte);
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).to(opts).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_int16(const std::vector<std::vector<std::vector<int16_t> > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<int16_t> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kShort)).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_int16_opt(const std::vector<std::vector<std::vector<int16_t> > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<int16_t> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kShort);
    return at::tensor(flat, TensorOptions().dtype(at::kShort)).to(opts).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_int32(const std::vector<std::vector<std::vector<int32_t> > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<int32_t> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kInt)).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_int32_opt(const std::vector<std::vector<std::vector<int32_t> > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<int32_t> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kInt);
    return at::tensor(flat, TensorOptions().dtype(at::kInt)).to(opts).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_int64(const std::vector<std::vector<std::vector<int64_t> > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<int64_t> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kLong)).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_int64_opt(const std::vector<std::vector<std::vector<int64_t> > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<int64_t> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kLong);
    return at::tensor(flat, TensorOptions().dtype(at::kLong)).to(opts).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_float(const std::vector<std::vector<std::vector<float> > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<float> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kFloat)).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_float_opt(const std::vector<std::vector<std::vector<float> > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<float> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kFloat);
    return at::tensor(flat, TensorOptions().dtype(at::kFloat)).to(opts).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_double(const std::vector<std::vector<std::vector<double> > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<double> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kDouble)).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_double_opt(const std::vector<std::vector<std::vector<double> > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<double> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kDouble);
    return at::tensor(flat, TensorOptions().dtype(at::kDouble)).to(opts).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_bool(const std::vector<std::vector<std::vector<bool> > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).to(at::kBool).reshape({d0, d1, d2});
}

inline Tensor tensor_md_3d_bool_opt(const std::vector<std::vector<std::vector<bool> > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2);
    for (const auto& m : values) for (const auto& r : m) for (auto v : r) flat.push_back(v ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
    TensorOptions opts = options;
    if (!opts.has_dtype()) { opts = opts.dtype(at::kBool); }
    return at::tensor(flat, TensorOptions(opts).dtype(at::kByte)).to(opts).reshape({d0, d1, d2});
}

inline Tensor tensor_md_4d_uint8(const std::vector<std::vector<std::vector<std::vector<uint8_t> > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_uint8_opt(const std::vector<std::vector<std::vector<std::vector<uint8_t> > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kByte);
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).to(opts).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_int16(const std::vector<std::vector<std::vector<std::vector<int16_t> > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<int16_t> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kShort)).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_int16_opt(const std::vector<std::vector<std::vector<std::vector<int16_t> > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<int16_t> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kShort);
    return at::tensor(flat, TensorOptions().dtype(at::kShort)).to(opts).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_int32(const std::vector<std::vector<std::vector<std::vector<int32_t> > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<int32_t> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kInt)).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_int32_opt(const std::vector<std::vector<std::vector<std::vector<int32_t> > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<int32_t> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kInt);
    return at::tensor(flat, TensorOptions().dtype(at::kInt)).to(opts).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_int64(const std::vector<std::vector<std::vector<std::vector<int64_t> > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<int64_t> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kLong)).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_int64_opt(const std::vector<std::vector<std::vector<std::vector<int64_t> > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<int64_t> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kLong);
    return at::tensor(flat, TensorOptions().dtype(at::kLong)).to(opts).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_float(const std::vector<std::vector<std::vector<std::vector<float> > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<float> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kFloat)).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_float_opt(const std::vector<std::vector<std::vector<std::vector<float> > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<float> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kFloat);
    return at::tensor(flat, TensorOptions().dtype(at::kFloat)).to(opts).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_double(const std::vector<std::vector<std::vector<std::vector<double> > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<double> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kDouble)).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_double_opt(const std::vector<std::vector<std::vector<std::vector<double> > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<double> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kDouble);
    return at::tensor(flat, TensorOptions().dtype(at::kDouble)).to(opts).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_bool(const std::vector<std::vector<std::vector<std::vector<bool> > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).to(at::kBool).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_4d_bool_opt(const std::vector<std::vector<std::vector<std::vector<bool> > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2 * d3);
    for (const auto& a : values) for (const auto& m : a) for (const auto& r : m) for (auto v : r) flat.push_back(v ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
    TensorOptions opts = options;
    if (!opts.has_dtype()) { opts = opts.dtype(at::kBool); }
    return at::tensor(flat, TensorOptions(opts).dtype(at::kByte)).to(opts).reshape({d0, d1, d2, d3});
}

inline Tensor tensor_md_5d_uint8(const std::vector<std::vector<std::vector<std::vector<std::vector<uint8_t> > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_uint8_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<uint8_t> > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kByte);
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).to(opts).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_int16(const std::vector<std::vector<std::vector<std::vector<std::vector<int16_t> > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<int16_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kShort)).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_int16_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<int16_t> > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<int16_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kShort);
    return at::tensor(flat, TensorOptions().dtype(at::kShort)).to(opts).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_int32(const std::vector<std::vector<std::vector<std::vector<std::vector<int32_t> > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<int32_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kInt)).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_int32_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<int32_t> > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<int32_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kInt);
    return at::tensor(flat, TensorOptions().dtype(at::kInt)).to(opts).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_int64(const std::vector<std::vector<std::vector<std::vector<std::vector<int64_t> > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<int64_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kLong)).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_int64_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<int64_t> > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<int64_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kLong);
    return at::tensor(flat, TensorOptions().dtype(at::kLong)).to(opts).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_float(const std::vector<std::vector<std::vector<std::vector<std::vector<float> > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<float> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kFloat)).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_float_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<float> > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<float> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kFloat);
    return at::tensor(flat, TensorOptions().dtype(at::kFloat)).to(opts).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_double(const std::vector<std::vector<std::vector<std::vector<std::vector<double> > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<double> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kDouble)).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_double_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<double> > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<double> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kDouble);
    return at::tensor(flat, TensorOptions().dtype(at::kDouble)).to(opts).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_bool(const std::vector<std::vector<std::vector<std::vector<std::vector<bool> > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).to(at::kBool).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_5d_bool_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<bool> > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4);
    for (const auto& a : values) for (const auto& b : a) for (const auto& m : b) for (const auto& r : m) for (auto v : r) flat.push_back(v ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
    TensorOptions opts = options;
    if (!opts.has_dtype()) { opts = opts.dtype(at::kBool); }
    return at::tensor(flat, TensorOptions(opts).dtype(at::kByte)).to(opts).reshape({d0, d1, d2, d3, d4});
}

inline Tensor tensor_md_6d_uint8(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<uint8_t> > > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_uint8_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<uint8_t> > > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kByte);
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).to(opts).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_int16(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<int16_t> > > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<int16_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kShort)).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_int16_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<int16_t> > > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<int16_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kShort);
    return at::tensor(flat, TensorOptions().dtype(at::kShort)).to(opts).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_int32(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<int32_t> > > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<int32_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kInt)).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_int32_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<int32_t> > > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<int32_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kInt);
    return at::tensor(flat, TensorOptions().dtype(at::kInt)).to(opts).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_int64(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<int64_t> > > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<int64_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kLong)).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_int64_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<int64_t> > > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<int64_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kLong);
    return at::tensor(flat, TensorOptions().dtype(at::kLong)).to(opts).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_float(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<float> > > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<float> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kFloat)).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_float_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<float> > > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<float> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kFloat);
    return at::tensor(flat, TensorOptions().dtype(at::kFloat)).to(opts).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_double(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<double> > > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<double> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v);
    return at::tensor(flat, TensorOptions().dtype(at::kDouble)).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_double_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<double> > > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<double> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v);
    TensorOptions opts = options.has_dtype() ? options : options.dtype(at::kDouble);
    return at::tensor(flat, TensorOptions().dtype(at::kDouble)).to(opts).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_bool(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<bool> > > > > >& values) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
    return at::tensor(flat, TensorOptions().dtype(at::kByte)).to(at::kBool).reshape({d0, d1, d2, d3, d4, d5});
}

inline Tensor tensor_md_6d_bool_opt(const std::vector<std::vector<std::vector<std::vector<std::vector<std::vector<bool> > > > > >& values, const TensorOptions& options) {
    int64_t d0 = (int64_t)values.size();
    int64_t d1 = values.empty() ? 0 : (int64_t)values[0].size();
    int64_t d2 = (d1 == 0) ? 0 : (int64_t)values[0][0].size();
    int64_t d3 = (d2 == 0) ? 0 : (int64_t)values[0][0][0].size();
    int64_t d4 = (d3 == 0) ? 0 : (int64_t)values[0][0][0][0].size();
    int64_t d5 = (d4 == 0) ? 0 : (int64_t)values[0][0][0][0][0].size();
    std::vector<uint8_t> flat;
    flat.reserve(d0 * d1 * d2 * d3 * d4 * d5);
    for (const auto& a : values) for (const auto& b : a) for (const auto& c : b) for (const auto& d : c) for (const auto& r : d) for (auto v : r) flat.push_back(v ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
    TensorOptions opts = options;
    if (!opts.has_dtype()) { opts = opts.dtype(at::kBool); }
    return at::tensor(flat, TensorOptions(opts).dtype(at::kByte)).to(opts).reshape({d0, d1, d2, d3, d4, d5});
}

// ============================================================================
// ★ tracer 安全的常量张量工厂 ★
//
// 为什么需要它
// ------------
// Java 侧用 `torch.tensor(float[])` 造张量时，JavaCPP 绑定走的是
// `at::tensor(at::ArrayRef<float>)`。该函数内部：
//     1) 调用 **dispatched** 的 `at::empty` 分配内存；
//     2) 用**非 dispatched** 的裸 memcpy 拷数据。
//
// TorchScript tracer 会拦截 dispatcher，于是把 `aten::empty`（一次未初始化的
// 分配）记录进图里，而 memcpy 对 tracer 完全不可见。结果：
//     %9  = aten::empty([4096], dtype=float)     ← 未初始化内存，权重内容全丢
//     %12 = aten::reshape(%9, [64, 64])
//     %25 = aten::linear(%22, %12, %18)
//
// 运行期 `aten::empty` 读到的是上一页残留内存 → 结果非确定性、
// 可能是随机值 / NaN / 0。
//
// 修法
// ----
// 用**不经过 dispatcher** 的 `at::detail::empty_cpu` 分配，再 memcpy 写内容：
//   * 没有 `aten::empty` 节点；
//   * tracer 会把结果记成带完整数据的 `prim::Constant[value=...]`。
//
// 另外一点：这些常量必须**自己拥有内存**（empty_cpu 分配的），
// 不能是 `from_blob` 指向外部缓冲区的视图 ——
// 后者的生命周期由 Java 侧控制，一旦 Java 侧释放，
// 图里捕获的常量就变成悬垂指针（表现为「同样的代码时对时错」）。
//
// 已用 scripts/cpp_trace_tensor_factory.cpp 在 C++ 层验证过 4 条路径：
//   A) at::tensor(ArrayRef<float>)        → aten::empty（内容丢失）★ 原 bug
//   B) at::detail::empty_cpu + memcpy     → prim::Constant（内容完整）✓
//   C) 张量在 trace 之外创建              → prim::Constant（内容完整）✓
//   D) at::from_blob + clone              → prim::Constant（内容完整）✓
//      （但 D 的常量内存由外部持有，有悬垂风险，故这里用 B）
// ============================================================================
// （注意：这里已经在 at::detail 命名空间内，不要再开一层）

inline Tensor tracer_safe_constant_f32(
    c10::ArrayRef<int64_t> sizes,
    const float* data,
    int64_t count) {
    std::vector<int64_t> shape(sizes.begin(), sizes.end());
    if (shape.empty()) shape.push_back(count);
    Tensor t = at::detail::empty_cpu(shape, at::kFloat);
    if (data != nullptr && count > 0) {
        std::memcpy(t.data_ptr(), data, (size_t)count * sizeof(float));
    }
    return t;
}

inline Tensor tracer_safe_constant_f64(
    c10::ArrayRef<int64_t> sizes,
    const double* data,
    int64_t count) {
    std::vector<int64_t> shape(sizes.begin(), sizes.end());
    if (shape.empty()) shape.push_back(count);
    Tensor t = at::detail::empty_cpu(shape, at::kDouble);
    if (data != nullptr && count > 0) {
        std::memcpy(t.data_ptr(), data, (size_t)count * sizeof(double));
    }
    return t;
}

inline Tensor tracer_safe_constant_i64(
    c10::ArrayRef<int64_t> sizes,
    const int64_t* data,
    int64_t count) {
    std::vector<int64_t> shape(sizes.begin(), sizes.end());
    if (shape.empty()) shape.push_back(count);
    Tensor t = at::detail::empty_cpu(shape, at::kLong);
    if (data != nullptr && count > 0) {
        std::memcpy(t.data_ptr(), data, (size_t)count * sizeof(int64_t));
    }
    return t;
}

inline Tensor tracer_safe_constant_i32(
    c10::ArrayRef<int64_t> sizes,
    const int32_t* data,
    int64_t count) {
    std::vector<int64_t> shape(sizes.begin(), sizes.end());
    if (shape.empty()) shape.push_back(count);
    Tensor t = at::detail::empty_cpu(shape, at::kInt);
    if (data != nullptr && count > 0) {
        std::memcpy(t.data_ptr(), data, (size_t)count * sizeof(int32_t));
    }
    return t;
}

inline Tensor tracer_safe_constant_bool(
    c10::ArrayRef<int64_t> sizes,
    const bool* data,
    int64_t count) {
    std::vector<int64_t> shape(sizes.begin(), sizes.end());
    if (shape.empty()) shape.push_back(count);
    Tensor t = at::detail::empty_cpu(shape, at::kBool);
    if (data != nullptr && count > 0) {
        std::memcpy(t.data_ptr(), data, (size_t)count * sizeof(bool));
    }
    return t;
}

} // namespace detail
} // namespace at

// C++ adapter for Python-style `tensor[indices] = value` (at::indexing::set_item).
// The overload set on at::indexing::set_item cannot be resolved by JavaCPP
// directly, so this wrapper fixes the TensorIndexVector signature.
namespace at { namespace detail {
inline void pytorch_set_item(
    const Tensor& self,
    const std::vector<at::indexing::TensorIndex>& indices,
    const Tensor& value) {
    at::indexing::set_item(self, c10::ArrayRef<at::indexing::TensorIndex>(indices), value);
}
}} // namespace at::detail

// Helper for at::indexing::TensorIndex(None): std::nullopt_t is not
// directly mappable by JavaCPP.
namespace at { namespace detail {
inline indexing::TensorIndex pytorch_tensor_index_none() {
    return indexing::TensorIndex(std::nullopt);
}
}} // namespace at::detail

// Compatibility: libtorch 2.15 GPU build dropped adjust_profiler_step from
// ExperimentalConfig, but the generated Java binding still carries it.
namespace torch { namespace profiler { namespace impl {
inline ExperimentalConfig experimental_config_compat(
    bool verbose, std::vector<std::string> performance_events,
    bool enable_cuda_sync_events, bool /*adjust_profiler_step*/,
    bool disable_external_correlation, bool profile_all_threads,
    bool capture_overload_names, bool record_python_gc_info,
    bool expose_kineto_event_metadata, std::string custom_profiler_config,
    bool adjust_timestamps, bool trace_only) {
    return ExperimentalConfig(verbose, std::move(performance_events),
        enable_cuda_sync_events, disable_external_correlation,
        profile_all_threads, capture_overload_names, record_python_gc_info,
        expose_kineto_event_metadata, std::move(custom_profiler_config),
        adjust_timestamps, trace_only);
}
}}}
