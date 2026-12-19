// Native Windows edition. The CUDA and OptiX libraries run in this process.
// Embed CPython for Bob's scene reader and image encoders. Never invoke a
// command shell or add the user's working directory to the module search path.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <windows.h>
#include <cstdio>
#include <string>

int wmain(int argc, wchar_t **argv) {
    std::wstring path(32768, L'\0');
    DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!length || length >= path.size()) {
        std::fputs("Cannot locate the Bob executable\n", stderr);
        return 1;
    }
    path.resize(length);

    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.parse_argv = 0;
    config.use_environment = 0;
    config.write_bytecode = 0;
    config.safe_path = 1;
    PyStatus status = PyConfig_SetString(&config, &config.program_name, path.c_str());
    if (!PyStatus_Exception(status)) status = PyConfig_SetArgv(&config, argc, argv);
    if (!PyStatus_Exception(status)) status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) Py_ExitStatusException(status);

    const std::wstring modules = path.substr(0, path.rfind(L'\\')) + L"\\runtime";
    PyObject *dir = PyUnicode_FromWideChar(modules.c_str(), modules.size());
    if (!dir || PyList_Insert(PySys_GetObject("path"), 0, dir) < 0) {
        PyErr_Print();
        Py_XDECREF(dir);
        Py_FinalizeEx();
        return 1;
    }
    Py_DECREF(dir);

    // The renderer and mesh kernels are linked into bob.exe. Expose only the
    // current image handle, so the bindings can resolve the exported C ABI.
    PyObject *image = PyLong_FromVoidPtr(GetModuleHandleW(nullptr));
    if (!image || PySys_SetObject("_bob_gpu_handle", image) < 0) {
        PyErr_Print();
        Py_XDECREF(image);
        Py_FinalizeEx();
        return 1;
    }
    Py_DECREF(image);

    // The entry point returns the original CPU exit code or the GPU job status.
    PyObject *module = PyImport_ImportModule("bob_cli");
    PyObject *result = module ? PyObject_CallMethod(module, "main", nullptr) : nullptr;
    int code = result ? static_cast<int>(PyLong_AsLong(result)) : 1;
    if (PyErr_Occurred()) {
        PyErr_Print();
        code = 1;
    }
    Py_XDECREF(result);
    Py_XDECREF(module);
    return Py_FinalizeEx() < 0 ? 120 : code;
}
