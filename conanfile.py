from conan import ConanFile
from conan.tools.cmake import CMakeDeps, CMakeToolchain, cmake_layout


class Lab12OpenGLConan(ConanFile):
    name = "lab12-opengl"
    version = "1.0.0"
    package_type = "application"

    description = "OpenGL 3.3 laboratory work: VBOs, uniforms and textures"
    settings = "os", "arch", "compiler", "build_type"

    default_options = {
        "glew/*:with_glu": "system",
    }

    requires = (
        "glfw/3.4",
        "glew/2.2.0",
    )

    def layout(self):
        """Use the standard CMake build/ and build/generators/ layout."""
        cmake_layout(self)

    def generate(self):
        """Generate CMake package files and the Conan toolchain."""
        CMakeDeps(self).generate()
        CMakeToolchain(self).generate()
