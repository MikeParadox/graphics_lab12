cmake_minimum_required(VERSION 3.20)
project(Lab12_OpenGL LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenGL REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(GLEW REQUIRED)

add_executable(lab12
    src/main.cpp
)

target_link_libraries(lab12 PRIVATE
    glfw
    GLEW::GLEW
    OpenGL::GL
)

if(MSVC)
    target_compile_options(lab12 PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(lab12 PRIVATE -Wall -Wextra -Wpedantic)
endif()
