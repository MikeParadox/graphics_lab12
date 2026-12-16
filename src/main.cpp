#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int kWindowWidth = 1100;
constexpr int kWindowHeight = 800;

// A compact column-major 4x4 matrix implementation. This keeps the project
// independent of an additional math library such as GLM.
struct Mat4 {
    std::array<float, 16> value{};
};

Mat4 identityMatrix() {
    Mat4 result{};
    result.value[0] = 1.0f;
    result.value[5] = 1.0f;
    result.value[10] = 1.0f;
    result.value[15] = 1.0f;
    return result;
}

Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 result{};
    for (int column = 0; column < 4; ++column) {
        for (int row = 0; row < 4; ++row) {
            for (int k = 0; k < 4; ++k) {
                result.value[static_cast<std::size_t>(column * 4 + row)] +=
                    a.value[static_cast<std::size_t>(k * 4 + row)] *
                    b.value[static_cast<std::size_t>(column * 4 + k)];
            }
        }
    }
    return result;
}

Mat4 translationMatrix(float x, float y, float z) {
    Mat4 result = identityMatrix();
    result.value[12] = x;
    result.value[13] = y;
    result.value[14] = z;
    return result;
}

Mat4 scaleMatrix(float x, float y, float z) {
    Mat4 result{};
    result.value[0] = x;
    result.value[5] = y;
    result.value[10] = z;
    result.value[15] = 1.0f;
    return result;
}

Mat4 rotationXMatrix(float angle) {
    Mat4 result = identityMatrix();
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    result.value[5] = c;
    result.value[6] = s;
    result.value[9] = -s;
    result.value[10] = c;
    return result;
}

Mat4 rotationYMatrix(float angle) {
    Mat4 result = identityMatrix();
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    result.value[0] = c;
    result.value[2] = -s;
    result.value[8] = s;
    result.value[10] = c;
    return result;
}

Mat4 perspectiveMatrix(float fovRadians, float aspect, float nearPlane, float farPlane) {
    const float safeAspect = std::max(aspect, 0.01f);
    const float tanHalfFov = std::tan(fovRadians * 0.5f);
    Mat4 result{};
    result.value[0] = 1.0f / (safeAspect * tanHalfFov);
    result.value[5] = 1.0f / tanHalfFov;
    result.value[10] = -(farPlane + nearPlane) / (farPlane - nearPlane);
    result.value[11] = -1.0f;
    result.value[14] = -(2.0f * farPlane * nearPlane) / (farPlane - nearPlane);
    return result;
}

Mat4 orthographicMatrix(float left, float right, float bottom, float top,
                        float nearPlane, float farPlane) {
    Mat4 result = identityMatrix();
    result.value[0] = 2.0f / (right - left);
    result.value[5] = 2.0f / (top - bottom);
    result.value[10] = -2.0f / (farPlane - nearPlane);
    result.value[12] = -(right + left) / (right - left);
    result.value[13] = -(top + bottom) / (top - bottom);
    result.value[14] = -(farPlane + nearPlane) / (farPlane - nearPlane);
    return result;
}

struct Vertex {
    float x, y, z;
    float r, g, b;
    float u, v;
};

struct Mesh {
    GLuint vao = 0;
    GLuint vbo = 0;
    GLsizei vertexCount = 0;
    GLenum primitive = GL_TRIANGLES;
};

struct AppState {
    int mode = 1;
    float tetraX = 0.0f;
    float tetraY = 0.0f;
    float tetraZ = 0.0f;
    float colorInfluence = 0.35f;
    float textureMix = 0.50f;
    float circleScaleX = 1.0f;
    float circleScaleY = 1.0f;
    bool titleDirty = true;
};

void addVertex(std::vector<Vertex>& vertices,
               const std::array<float, 3>& position,
               const std::array<float, 3>& color,
               float u = 0.0f, float v = 0.0f) {
    vertices.push_back(Vertex{
        position[0], position[1], position[2],
        color[0], color[1], color[2], u, v
    });
}

void addTriangle(std::vector<Vertex>& vertices,
                 const std::array<float, 3>& a,
                 const std::array<float, 3>& b,
                 const std::array<float, 3>& c,
                 const std::array<float, 3>& ca,
                 const std::array<float, 3>& cb,
                 const std::array<float, 3>& cc) {
    addVertex(vertices, a, ca);
    addVertex(vertices, b, cb);
    addVertex(vertices, c, cc);
}

Mesh uploadMesh(const std::vector<Vertex>& vertices, GLenum primitive) {
    Mesh mesh{};
    mesh.primitive = primitive;
    mesh.vertexCount = static_cast<GLsizei>(vertices.size());

    glGenVertexArrays(1, &mesh.vao);
    glGenBuffers(1, &mesh.vbo);

    glBindVertexArray(mesh.vao);
    glBindBuffer(GL_ARRAY_BUFFER, mesh.vbo);
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(vertices.size() * sizeof(Vertex)),
                 vertices.data(), GL_STATIC_DRAW);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          reinterpret_cast<void*>(offsetof(Vertex, x)));
    glEnableVertexAttribArray(0);

    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          reinterpret_cast<void*>(offsetof(Vertex, r)));
    glEnableVertexAttribArray(1);

    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          reinterpret_cast<void*>(offsetof(Vertex, u)));
    glEnableVertexAttribArray(2);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);
    return mesh;
}

std::vector<Vertex> createTetrahedronVertices() {
    const std::array<float, 3> top       = { 0.0f,  0.90f,  0.00f};
    const std::array<float, 3> frontL    = {-0.82f, -0.62f,  0.68f};
    const std::array<float, 3> frontR    = { 0.82f, -0.62f,  0.68f};
    const std::array<float, 3> back      = { 0.00f, -0.62f, -0.82f};

    const std::array<float, 3> cTop   = {1.00f, 0.28f, 0.35f};
    const std::array<float, 3> cLeft  = {0.20f, 0.85f, 0.96f};
    const std::array<float, 3> cRight = {1.00f, 0.78f, 0.20f};
    const std::array<float, 3> cBack  = {0.62f, 0.36f, 1.00f};

    std::vector<Vertex> vertices;
    vertices.reserve(12);
    // Four triangular faces. The non-zero X/Y rotations in the model matrix
    // expose several faces at once, making the tetrahedron visibly 3D.
    addTriangle(vertices, top, frontL, frontR, cTop, cLeft, cRight);
    addTriangle(vertices, top, frontR, back, cTop, cRight, cBack);
    addTriangle(vertices, top, back, frontL, cTop, cBack, cLeft);
    addTriangle(vertices, frontL, back, frontR, cLeft, cBack, cRight);
    return vertices;
}

std::vector<Vertex> createCubeVertices() {
    using Position = std::array<float, 3>;
    using Color = std::array<float, 3>;
    struct Face {
        std::array<Position, 4> p;
        Color color;
    };

    const std::array<Face, 6> faces = {{
        Face{{Position{-0.5f,-0.5f, 0.5f}, Position{ 0.5f,-0.5f, 0.5f},
              Position{ 0.5f, 0.5f, 0.5f}, Position{-0.5f, 0.5f, 0.5f}},
             Color{1.00f, 0.82f, 0.82f}},
        Face{{Position{ 0.5f,-0.5f,-0.5f}, Position{-0.5f,-0.5f,-0.5f},
              Position{-0.5f, 0.5f,-0.5f}, Position{ 0.5f, 0.5f,-0.5f}},
             Color{0.82f, 0.88f, 1.00f}},
        Face{{Position{-0.5f,-0.5f,-0.5f}, Position{-0.5f,-0.5f, 0.5f},
              Position{-0.5f, 0.5f, 0.5f}, Position{-0.5f, 0.5f,-0.5f}},
             Color{0.80f, 1.00f, 0.88f}},
        Face{{Position{ 0.5f,-0.5f, 0.5f}, Position{ 0.5f,-0.5f,-0.5f},
              Position{ 0.5f, 0.5f,-0.5f}, Position{ 0.5f, 0.5f, 0.5f}},
             Color{1.00f, 0.94f, 0.76f}},
        Face{{Position{-0.5f, 0.5f, 0.5f}, Position{ 0.5f, 0.5f, 0.5f},
              Position{ 0.5f, 0.5f,-0.5f}, Position{-0.5f, 0.5f,-0.5f}},
             Color{0.92f, 0.82f, 1.00f}},
        Face{{Position{-0.5f,-0.5f,-0.5f}, Position{ 0.5f,-0.5f,-0.5f},
              Position{ 0.5f,-0.5f, 0.5f}, Position{-0.5f,-0.5f, 0.5f}},
             Color{0.82f, 0.96f, 1.00f}}
    }};

    const std::array<std::array<float, 2>, 4> uv = {{
        {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}
    }};
    const std::array<int, 6> triangleOrder = {{0, 1, 2, 0, 2, 3}};
    const std::array<float, 4> brightness = {{0.72f, 0.92f, 1.00f, 0.82f}};

    std::vector<Vertex> vertices;
    vertices.reserve(36);
    for (const Face& face : faces) {
        for (int index : triangleOrder) {
            const float factor = brightness[static_cast<std::size_t>(index)];
            const Color color = {
                face.color[0] * factor,
                face.color[1] * factor,
                face.color[2] * factor
            };
            addVertex(vertices, face.p[static_cast<std::size_t>(index)], color,
                      uv[static_cast<std::size_t>(index)][0],
                      uv[static_cast<std::size_t>(index)][1]);
        }
    }
    return vertices;
}

std::array<float, 3> hsvToRgb(float hue) {
    hue = hue - std::floor(hue);
    const float h = hue * 6.0f;
    const int sector = static_cast<int>(std::floor(h));
    const float f = h - static_cast<float>(sector);
    const float p = 0.0f;
    const float q = 1.0f - f;
    const float t = f;

    switch (sector % 6) {
        case 0: return {1.0f, t, p};
        case 1: return {q, 1.0f, p};
        case 2: return {p, 1.0f, t};
        case 3: return {p, q, 1.0f};
        case 4: return {t, p, 1.0f};
        default: return {1.0f, p, q};
    }
}

std::vector<Vertex> createHueCircleVertices() {
    constexpr int segments = 240;
    constexpr float radius = 0.90f;
    std::vector<Vertex> vertices;
    vertices.reserve(static_cast<std::size_t>(segments + 2));

    // The center is white. Vertex-color interpolation creates the white-to-Hue
    // gradient on each triangle of the fan.
    addVertex(vertices, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
    for (int i = 0; i <= segments; ++i) {
        const float hue = static_cast<float>(i) / static_cast<float>(segments);
        const float angle = 2.0f * kPi * hue;
        const std::array<float, 3> position = {
            radius * std::cos(angle),
            radius * std::sin(angle),
            0.0f
        };
        addVertex(vertices, position, hsvToRgb(hue));
    }
    return vertices;
}

std::uint8_t toByte(float value) {
    const float bounded = std::clamp(value, 0.0f, 255.0f);
    return static_cast<std::uint8_t>(bounded + 0.5f);
}

std::vector<std::uint8_t> makeTexturePixels(int kind, int size) {
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(size * size * 3));
    const std::array<std::array<float, 3>, 6> palette = {{
        {{35.0f, 180.0f, 210.0f}}, {{235.0f, 115.0f, 75.0f}},
        {{245.0f, 205.0f, 75.0f}}, {{115.0f, 95.0f, 210.0f}},
        {{65.0f, 185.0f, 135.0f}}, {{220.0f, 95.0f, 160.0f}}
    }};

    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;

            if (kind == 0) {
                // Bright geometric tile texture for the texture + vertex-color task.
                const int tileX = x / 32;
                const int tileY = y / 32;
                const auto& base = palette[static_cast<std::size_t>((tileX * 2 + tileY * 3) % 6)];
                const int localX = x % 32;
                const int localY = y % 32;
                const bool grout = localX < 2 || localY < 2;
                const float wave = 0.88f + 0.12f * std::sin(static_cast<float>(x + y) * 0.075f);
                const float factor = grout ? 0.38f : wave;
                r = base[0] * factor;
                g = base[1] * factor;
                b = base[2] * factor;
            } else if (kind == 1) {
                // Staggered brick wall with dark mortar lines.
                const int row = y / 32;
                const int shiftedX = (x + (row % 2) * 32) % 64;
                const int localY = y % 32;
                const bool mortar = shiftedX < 4 || localY < 4;
                const float variation = 0.90f + 0.10f * std::sin(static_cast<float>(x * 3 + y) * 0.12f);
                if (mortar) {
                    r = 62.0f; g = 62.0f; b = 66.0f;
                } else {
                    const float brickShade = ((row + x / 64) % 3 == 0) ? 1.0f : 0.88f;
                    r = 185.0f * variation * brickShade;
                    g = 78.0f * variation * brickShade;
                    b = 58.0f * variation * brickShade;
                }
            } else {
                // Warm wood with gently varying grain and a few darker knots.
                const float xf = static_cast<float>(x);
                const float yf = static_cast<float>(y);
                const float grain = std::sin(yf * 0.105f + 2.4f * std::sin(xf * 0.025f))
                                  + 0.35f * std::sin(yf * 0.31f + xf * 0.012f);
                const float knotDx = (xf - 72.0f) / 18.0f;
                const float knotDy = (yf - 155.0f) / 34.0f;
                const float knot = std::exp(-(knotDx * knotDx + knotDy * knotDy));
                const float shade = 1.0f + 0.075f * grain - 0.28f * knot;
                r = 168.0f * shade;
                g = 104.0f * shade;
                b = 53.0f * shade;
            }

            const std::size_t offset = static_cast<std::size_t>((y * size + x) * 3);
            pixels[offset + 0] = toByte(r);
            pixels[offset + 1] = toByte(g);
            pixels[offset + 2] = toByte(b);
        }
    }
    return pixels;
}

GLuint createTexture(int kind) {
    constexpr int textureSize = 256;
    const std::vector<std::uint8_t> pixels = makeTexturePixels(kind, textureSize);

    GLuint texture = 0;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, textureSize, textureSize, 0,
                 GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glBindTexture(GL_TEXTURE_2D, 0);
    return texture;
}

GLuint compileShader(GLenum type, const char* source) {
    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint success = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (success != GL_TRUE) {
        GLint logLength = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &logLength);
        std::string log(static_cast<std::size_t>(std::max(logLength, 1)), '\0');
        glGetShaderInfoLog(shader, logLength, nullptr, log.data());
        glDeleteShader(shader);
        throw std::runtime_error("Ошибка компиляции шейдера:\n" + log);
    }
    return shader;
}

GLuint createShaderProgram() {
    static constexpr const char* vertexShaderSource = R"GLSL(
        #version 330 core
        layout (location = 0) in vec3 aPosition;
        layout (location = 1) in vec3 aColor;
        layout (location = 2) in vec2 aTexCoord;

        uniform mat4 uModel;
        uniform mat4 uView;
        uniform mat4 uProjection;

        out vec3 vColor;
        out vec2 vTexCoord;

        void main() {
            vColor = aColor;
            vTexCoord = aTexCoord;
            gl_Position = uProjection * uView * uModel * vec4(aPosition, 1.0);
        }
    )GLSL";

    static constexpr const char* fragmentShaderSource = R"GLSL(
        #version 330 core
        in vec3 vColor;
        in vec2 vTexCoord;

        uniform int uMode;
        uniform sampler2D uTexture0;
        uniform sampler2D uTexture1;
        uniform float uColorInfluence;
        uniform float uTextureMix;

        out vec4 FragColor;

        void main() {
            if (uMode == 1) {
                vec3 texColor = texture(uTexture0, vTexCoord).rgb;
                FragColor = vec4(mix(texColor, vColor, uColorInfluence), 1.0);
            } else if (uMode == 2) {
                vec3 colorA = texture(uTexture0, vTexCoord).rgb;
                vec3 colorB = texture(uTexture1, vTexCoord).rgb;
                FragColor = vec4(mix(colorA, colorB, uTextureMix), 1.0);
            } else {
                FragColor = vec4(vColor, 1.0);
            }
        }
    )GLSL";

    const GLuint vertexShader = compileShader(GL_VERTEX_SHADER, vertexShaderSource);
    const GLuint fragmentShader = compileShader(GL_FRAGMENT_SHADER, fragmentShaderSource);
    const GLuint program = glCreateProgram();
    glAttachShader(program, vertexShader);
    glAttachShader(program, fragmentShader);
    glLinkProgram(program);

    GLint success = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);

    if (success != GL_TRUE) {
        GLint logLength = 0;
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, &logLength);
        std::string log(static_cast<std::size_t>(std::max(logLength, 1)), '\0');
        glGetProgramInfoLog(program, logLength, nullptr, log.data());
        glDeleteProgram(program);
        throw std::runtime_error("Ошибка компоновки шейдерной программы:\n" + log);
    }
    return program;
}

void resetParameters(AppState& app) {
    app.tetraX = 0.0f;
    app.tetraY = 0.0f;
    app.tetraZ = 0.0f;
    app.colorInfluence = 0.35f;
    app.textureMix = 0.50f;
    app.circleScaleX = 1.0f;
    app.circleScaleY = 1.0f;
}

void keyCallback(GLFWwindow* window, int key, int /*scancode*/, int action, int /*mods*/) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT) {
        return;
    }

    auto* app = static_cast<AppState*>(glfwGetWindowUserPointer(window));
    if (app == nullptr) {
        return;
    }

    if (key == GLFW_KEY_ESCAPE) {
        glfwSetWindowShouldClose(window, GLFW_TRUE);
        return;
    }

    if (key >= GLFW_KEY_1 && key <= GLFW_KEY_4) {
        app->mode = key - GLFW_KEY_0;
        app->titleDirty = true;
        return;
    }

    if (key == GLFW_KEY_0) {
        resetParameters(*app);
        app->titleDirty = true;
        return;
    }

    constexpr float moveStep = 0.10f;
    constexpr float scaleStep = 0.05f;
    constexpr float blendStep = 0.05f;

    if (app->mode == 1) {
        if (key == GLFW_KEY_LEFT)  app->tetraX -= moveStep;
        if (key == GLFW_KEY_RIGHT) app->tetraX += moveStep;
        if (key == GLFW_KEY_UP)    app->tetraY += moveStep;
        if (key == GLFW_KEY_DOWN)  app->tetraY -= moveStep;
        if (key == GLFW_KEY_Q)     app->tetraZ -= moveStep;
        if (key == GLFW_KEY_E)     app->tetraZ += moveStep;
        app->tetraX = std::clamp(app->tetraX, -2.5f, 2.5f);
        app->tetraY = std::clamp(app->tetraY, -2.0f, 2.0f);
        app->tetraZ = std::clamp(app->tetraZ, -2.0f, 2.0f);
        app->titleDirty = true;
    } else if (app->mode == 2) {
        if (key == GLFW_KEY_A) app->colorInfluence -= blendStep;
        if (key == GLFW_KEY_D) app->colorInfluence += blendStep;
        app->colorInfluence = std::clamp(app->colorInfluence, 0.0f, 1.0f);
        app->titleDirty = true;
    } else if (app->mode == 3) {
        if (key == GLFW_KEY_A) app->textureMix -= blendStep;
        if (key == GLFW_KEY_D) app->textureMix += blendStep;
        app->textureMix = std::clamp(app->textureMix, 0.0f, 1.0f);
        app->titleDirty = true;
    } else if (app->mode == 4) {
        if (key == GLFW_KEY_LEFT)  app->circleScaleX -= scaleStep;
        if (key == GLFW_KEY_RIGHT) app->circleScaleX += scaleStep;
        if (key == GLFW_KEY_DOWN)  app->circleScaleY -= scaleStep;
        if (key == GLFW_KEY_UP)    app->circleScaleY += scaleStep;
        app->circleScaleX = std::clamp(app->circleScaleX, 0.20f, 1.45f);
        app->circleScaleY = std::clamp(app->circleScaleY, 0.20f, 1.45f);
        app->titleDirty = true;
    }
}

std::string makeWindowTitle(const AppState& app) {
    std::ostringstream title;
    title << "Lab 12 | ";
    switch (app.mode) {
        case 1:
            title << "Gradient tetrahedron | Arrows: X/Y, Q/E: Z | "
                  << "offset = (" << app.tetraX << ", " << app.tetraY << ", " << app.tetraZ << ")";
            break;
        case 2:
            title << "Textured cube + vertex colors | A/D: color influence "
                  << static_cast<int>(std::round(app.colorInfluence * 100.0f)) << "%";
            break;
        case 3:
            title << "Two blended textures | A/D: texture 2 share "
                  << static_cast<int>(std::round(app.textureMix * 100.0f)) << "%";
            break;
        case 4:
            title << "HSV gradient circle | Arrows: X/Y scale "
                  << app.circleScaleX << " / " << app.circleScaleY;
            break;
        default:
            title << "OpenGL lab";
            break;
    }
    title << " | 1-4: mode, 0: reset, Esc: exit";
    return title.str();
}

void setMatrixUniform(GLuint program, const char* name, const Mat4& matrix) {
    const GLint location = glGetUniformLocation(program, name);
    glUniformMatrix4fv(location, 1, GL_FALSE, matrix.value.data());
}

void destroyMesh(Mesh& mesh) {
    if (mesh.vbo != 0) glDeleteBuffers(1, &mesh.vbo);
    if (mesh.vao != 0) glDeleteVertexArrays(1, &mesh.vao);
    mesh = Mesh{};
}

} // namespace

int main() {
    if (glfwInit() != GLFW_TRUE) {
        std::cerr << "Не удалось инициализировать GLFW.\n";
        return 1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#endif

    GLFWwindow* window = glfwCreateWindow(kWindowWidth, kWindowHeight,
                                          "Lab 12 | OpenGL", nullptr, nullptr);
    if (window == nullptr) {
        std::cerr << "Не удалось создать окно OpenGL 3.3.\n";
        glfwTerminate();
        return 1;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    glewExperimental = GL_TRUE;
    const GLenum glewStatus = glewInit();
    if (glewStatus != GLEW_OK) {
        std::cerr << "Ошибка инициализации GLEW: "
                  << reinterpret_cast<const char*>(glewGetErrorString(glewStatus)) << '\n';
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }
    // GLEW may leave GL_INVALID_ENUM after initialization on a core context.
    (void)glGetError();

    std::cout << "OpenGL: " << glGetString(GL_VERSION) << '\n';
    std::cout << "Renderer: " << glGetString(GL_RENDERER) << '\n';

    AppState app;
    glfwSetWindowUserPointer(window, &app);
    glfwSetKeyCallback(window, keyCallback);

    GLuint shaderProgram = 0;
    GLuint textureMosaic = 0;
    GLuint textureBrick = 0;
    GLuint textureWood = 0;
    Mesh tetrahedron;
    Mesh cube;
    Mesh hueCircle;

    try {
        shaderProgram = createShaderProgram();
        tetrahedron = uploadMesh(createTetrahedronVertices(), GL_TRIANGLES);
        cube = uploadMesh(createCubeVertices(), GL_TRIANGLES);
        hueCircle = uploadMesh(createHueCircleVertices(), GL_TRIANGLE_FAN);

        // The procedural textures are generated in memory; no image-loader
        // library or external texture files are required.
        textureMosaic = createTexture(0);
        textureBrick = createTexture(1);
        textureWood = createTexture(2);

        glUseProgram(shaderProgram);
        glUniform1i(glGetUniformLocation(shaderProgram, "uTexture0"), 0);
        glUniform1i(glGetUniformLocation(shaderProgram, "uTexture1"), 1);

        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
        glEnable(GL_MULTISAMPLE);
        glDisable(GL_CULL_FACE);

        while (glfwWindowShouldClose(window) == GLFW_FALSE) {
            glfwPollEvents();

            if (app.titleDirty) {
                const std::string title = makeWindowTitle(app);
                glfwSetWindowTitle(window, title.c_str());
                app.titleDirty = false;
            }

            int framebufferWidth = 0;
            int framebufferHeight = 0;
            glfwGetFramebufferSize(window, &framebufferWidth, &framebufferHeight);
            const int safeFramebufferWidth = std::max(framebufferWidth, 1);
            const int safeFramebufferHeight = std::max(framebufferHeight, 1);
            glViewport(0, 0, framebufferWidth, framebufferHeight);

            glClearColor(0.055f, 0.065f, 0.095f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

            glUseProgram(shaderProgram);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, textureMosaic);
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, textureBrick);

            const float aspect = static_cast<float>(safeFramebufferWidth) /
                                static_cast<float>(safeFramebufferHeight);
            const float currentTime = static_cast<float>(glfwGetTime());

            Mat4 model = identityMatrix();
            Mat4 view = identityMatrix();
            Mat4 projection = identityMatrix();
            int shaderMode = 0;
            Mesh* activeMesh = nullptr;

            if (app.mode == 1) {
                // The tetrahedron has a fixed 3D orientation and can be moved
                // in X/Y/Z. The resulting matrix is sent to GLSL as a uniform.
                model = multiply(
                    translationMatrix(app.tetraX, app.tetraY, app.tetraZ),
                    multiply(rotationYMatrix(0.72f), rotationXMatrix(0.38f)));
                view = translationMatrix(0.0f, 0.0f, -4.6f);
                projection = perspectiveMatrix(45.0f * kPi / 180.0f, aspect, 0.1f, 100.0f);
                activeMesh = &tetrahedron;
                shaderMode = 0;
            } else if (app.mode == 2) {
                // Texture unit 0 contains the mosaic. Vertex colors are blended
                // with it in the fragment shader using uColorInfluence.
                model = multiply(rotationYMatrix(currentTime * 0.62f),
                                 rotationXMatrix(currentTime * 0.43f));
                view = translationMatrix(0.0f, 0.0f, -4.2f);
                projection = perspectiveMatrix(45.0f * kPi / 180.0f, aspect, 0.1f, 100.0f);
                activeMesh = &cube;
                shaderMode = 1;
            } else if (app.mode == 3) {
                // Brick and wood textures are bound to texture units 0 and 1.
                glActiveTexture(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, textureBrick);
                glActiveTexture(GL_TEXTURE1);
                glBindTexture(GL_TEXTURE_2D, textureWood);
                model = multiply(rotationYMatrix(currentTime * 0.62f),
                                 rotationXMatrix(currentTime * 0.43f));
                view = translationMatrix(0.0f, 0.0f, -4.2f);
                projection = perspectiveMatrix(45.0f * kPi / 180.0f, aspect, 0.1f, 100.0f);
                activeMesh = &cube;
                shaderMode = 2;
            } else {
                // Orthographic projection keeps the HSV disk flat on screen.
                const float halfHeight = 1.15f;
                const float halfWidth = halfHeight * aspect;
                model = scaleMatrix(app.circleScaleX, app.circleScaleY, 1.0f);
                view = identityMatrix();
                projection = orthographicMatrix(-halfWidth, halfWidth,
                                                -halfHeight, halfHeight, -1.0f, 1.0f);
                activeMesh = &hueCircle;
                shaderMode = 0;
            }

            setMatrixUniform(shaderProgram, "uModel", model);
            setMatrixUniform(shaderProgram, "uView", view);
            setMatrixUniform(shaderProgram, "uProjection", projection);
            glUniform1i(glGetUniformLocation(shaderProgram, "uMode"), shaderMode);
            glUniform1f(glGetUniformLocation(shaderProgram, "uColorInfluence"), app.colorInfluence);
            glUniform1f(glGetUniformLocation(shaderProgram, "uTextureMix"), app.textureMix);

            glBindVertexArray(activeMesh->vao);
            glDrawArrays(activeMesh->primitive, 0, activeMesh->vertexCount);
            glBindVertexArray(0);

            glfwSwapBuffers(window);
        }
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        destroyMesh(tetrahedron);
        destroyMesh(cube);
        destroyMesh(hueCircle);
        if (textureMosaic != 0) glDeleteTextures(1, &textureMosaic);
        if (textureBrick != 0) glDeleteTextures(1, &textureBrick);
        if (textureWood != 0) glDeleteTextures(1, &textureWood);
        if (shaderProgram != 0) glDeleteProgram(shaderProgram);
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    destroyMesh(tetrahedron);
    destroyMesh(cube);
    destroyMesh(hueCircle);
    if (textureMosaic != 0) glDeleteTextures(1, &textureMosaic);
    if (textureBrick != 0) glDeleteTextures(1, &textureBrick);
    if (textureWood != 0) glDeleteTextures(1, &textureWood);
    if (shaderProgram != 0) glDeleteProgram(shaderProgram);

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
