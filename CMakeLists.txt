cmake_minimum_required(VERSION 3.10)

project(fourdrenderer)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(SDL2 REQUIRED sdl2)

add_executable(fourdrenderer main.cpp)

target_include_directories(fourdrenderer PRIVATE ${SDL2_INCLUDE_DIRS})
target_compile_options(fourdrenderer PRIVATE ${SDL2_CFLAGS_OTHER})

target_compile_options(fourdrenderer PRIVATE -march=native -ffast-math)

find_package(OpenGL REQUIRED)

# raymarch.frag is loaded at runtime from the source dir, so edits don't need a rebuild.
target_compile_definitions(fourdrenderer PRIVATE SHADER_DIR="${CMAKE_SOURCE_DIR}")

target_link_libraries(fourdrenderer PRIVATE ${SDL2_LIBRARIES} OpenGL::GL)

install(TARGETS fourdrenderer RUNTIME DESTINATION bin)
