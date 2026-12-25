# llama-quant-advisor-impl: modular hardware-aware dynamic quantization library

set(TARGET llama-quant-advisor-impl)

add_library(${TARGET}
    schema.cpp
    imatrix_blend.cpp
    inspect.cpp
    swapper.cpp
    bench.cpp
    quant_probe.cpp
    quant_solve.cpp
    verify.cpp
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PUBLIC llama-fit-advisor-impl llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE highs)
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

# unit tests (offline solver, imatrix blending, schemas, soft gates, trust region)

if(LLAMA_BUILD_TESTS)
    add_executable(test-quant-advisor test-quant-advisor.cpp)
    target_link_libraries(test-quant-advisor PRIVATE llama-quant-advisor-impl)
    target_compile_features(test-quant-advisor PRIVATE cxx_std_17)
    add_test(NAME test-quant-advisor COMMAND test-quant-advisor)
endif()
