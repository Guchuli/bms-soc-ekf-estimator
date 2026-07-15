cmake_minimum_required(VERSION 3.16)
project(bms_soc_ekf C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

add_library(bms_ekf STATIC src/bms_ekf.c)
target_include_directories(bms_ekf PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(NOT MSVC)
    target_compile_options(bms_ekf PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_link_libraries(bms_ekf PUBLIC m)
endif()

add_executable(bms_ekf_demo examples/main.c)
target_link_libraries(bms_ekf_demo PRIVATE bms_ekf)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_bms_ekf tests/test_bms_ekf.c)
    target_link_libraries(test_bms_ekf PRIVATE bms_ekf)
    add_test(NAME bms_ekf_unit_tests COMMAND test_bms_ekf)
endif()
