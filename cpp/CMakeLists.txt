cmake_minimum_required(VERSION 3.16)
project(FaceRecognitionSystem VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ─── Find OpenCV ──────────────────────────────────────────────────────────────
find_package(OpenCV 4.5 REQUIRED COMPONENTS core imgproc highgui dnn videoio)
message(STATUS "OpenCV version: ${OpenCV_VERSION}")

# ─── Release flags ────────────────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -O3 -march=native)

# ─── Library ──────────────────────────────────────────────────────────────────
add_library(face_recog_lib STATIC
    src/FaceAnalyzer.cpp
)
target_include_directories(face_recog_lib PUBLIC include)
target_link_libraries(face_recog_lib PUBLIC ${OpenCV_LIBS})

# ─── Executable ───────────────────────────────────────────────────────────────
add_executable(face_analysis src/main.cpp)
target_link_libraries(face_analysis PRIVATE face_recog_lib)

# ─── Install ──────────────────────────────────────────────────────────────────
install(TARGETS face_analysis DESTINATION bin)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/models/ DESTINATION share/face_analysis/models)
