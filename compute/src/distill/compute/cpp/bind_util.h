/**
 * bind_util.h — list a struct's plain fields once; bind them and build to_dict() from that list.
 *
 * Each struct declares
 *
 *     using Self = Foo;
 *     static auto fields() { return std::make_tuple(DISTILL_FIELD(a), DISTILL_FIELD(b)); }
 *
 * bind_struct<Foo>() then exposes every listed field read/write and def_to_dict() returns exactly
 * those fields, so the two cannot drift apart. Containers of structs (history, results, layers)
 * are bound by hand and stay out of to_dict().
 */
#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <tuple>
#include <utility>

namespace py = pybind11;

#define DISTILL_FIELD(name) std::make_pair(#name, &Self::name)

template <class T>
py::class_<T> bind_struct(py::module_& m, const char* name) {
    py::class_<T> cls(m, name);
    cls.def(py::init<>());
    std::apply([&cls](const auto&... f) { (cls.def_readwrite(f.first, f.second), ...); }, T::fields());
    return cls;
}

template <class T>
py::dict fields_dict(const T& obj) {
    py::dict d;
    std::apply([&](const auto&... f) { ((d[f.first] = obj.*(f.second)), ...); }, T::fields());
    return d;
}

template <class T>
void def_to_dict(py::class_<T>& cls) {
    cls.def("to_dict", [](const T& obj) { return fields_dict(obj); });
}
