# llama-quant-advisor-cuda: optional native CUDA quantization accelerator (Phase 2 & 2b)
if(GGML_CUDA)
    find_package(CUDAToolkit REQUIRED)
    enable_language(CUDA)
    # llama-quant-advisor-cuda is always SHARED (dlopen'd by cuda_quant_bridge.py), so ensure
    # ggml-base is built with -fPIC even when the user configures with -DBUILD_SHARED_LIBS=OFF.
    if(TARGET ggml-base)
        set_target_properties(ggml-base PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()
    add_library(llama-quant-advisor-cuda SHARED cuda_quantize.cu cuda_iq_tables.cpp)
    set_target_properties(llama-quant-advisor-cuda PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        WINDOWS_EXPORT_ALL_SYMBOLS ON
    )
    if(DEFINED CMAKE_CUDA_ARCHITECTURES)
        set_target_properties(llama-quant-advisor-cuda PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    endif()
    target_include_directories(llama-quant-advisor-cuda
        PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}
        PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src ${CMAKE_SOURCE_DIR}/ggml/include
    )
    # --fmad=false guarantees IEEE-754 parity with CPU ggml-quants.c (compiled without FMA)
    target_compile_options(llama-quant-advisor-cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    target_link_libraries(llama-quant-advisor-cuda PRIVATE ggml-base CUDA::cudart ${CMAKE_THREAD_LIBS_INIT})
    target_compile_features(llama-quant-advisor-cuda PUBLIC cxx_std_17)
    if(LLAMA_TOOLS_INSTALL)
        install(TARGETS llama-quant-advisor-cuda LIBRARY)
    endif()
endif()

# llama-quant-advisor-impl: modular hardware-aware dynamic quantization library

set(TARGET llama-quant-advisor-impl)

set(QA_IMPL_SOURCES
    schema.cpp
    imatrix_blend.cpp
    imatrix_collect.cpp
    inspect.cpp
    swapper.cpp
    stream_loader.cpp
    bench.cpp
    quant_probe.cpp
    quant_solve.cpp
    verify.cpp
)
if(NOT GGML_CUDA)
    list(APPEND QA_IMPL_SOURCES cuda_quantize_stub.cpp)
endif()

add_library(${TARGET} ${QA_IMPL_SOURCES})
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PUBLIC llama-fit-advisor-impl llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE highs)
if(GGML_CUDA)
    target_link_libraries(${TARGET} PUBLIC llama-quant-advisor-cuda)
endif()
target_compile_features(${TARGET} PUBLIC cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-quant-advisor executable

set(TARGET llama-quant-advisor)

add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PRIVATE llama-quant-advisor-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

# unit tests (offline solver, imatrix blending, schemas, soft gates, trust region, CUDA quantizer parity)

if(LLAMA_BUILD_TESTS)
    add_executable(test-quant-advisor test-quant-advisor.cpp)
    target_link_libraries(test-quant-advisor PRIVATE llama-quant-advisor-impl)
    target_compile_features(test-quant-advisor PRIVATE cxx_std_17)
    add_test(NAME test-quant-advisor COMMAND test-quant-advisor)

    if(GGML_CUDA)
        add_executable(test-cuda-quantize test-cuda-quantize.cpp)
        target_link_libraries(test-cuda-quantize PRIVATE llama-quant-advisor-cuda ggml-base ${CMAKE_THREAD_LIBS_INIT})
        target_compile_features(test-cuda-quantize PRIVATE cxx_std_17)
        add_test(NAME test-cuda-quantize COMMAND test-cuda-quantize)
    endif()
endif()
