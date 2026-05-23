#include "FaceAnalyzer.hpp"
#include <iostream>
#include <string>
#include <csignal>
#include <atomic>

// ─── Graceful shutdown ────────────────────────────────────────────────────────
static std::atomic<bool> g_running{true};
void signalHandler(int) { g_running = false; }

// ─── CLI helpers ─────────────────────────────────────────────────────────────
void printBanner() {
    std::cout << R"(
╔═══════════════════════════════════════════════════════╗
║          Real-Time Face Analysis System               ║
║   Age · Gender · Emotion  │  OpenCV DNN · C++17       ║
╚═══════════════════════════════════════════════════════╝
)" << '\n';
}

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --camera  <id>   Camera index        (default: 0)\n"
              << "  --video   <path> Video file path     (optional)\n"
              << "  --models  <dir>  Directory of models (default: ./models)\n"
              << "  --thresh  <f>    Detection threshold (default: 0.7)\n"
              << "  --save    <path> Save output video   (optional)\n"
              << "  --no-display     Headless mode\n"
              << "  -h / --help      Show this help\n";
}

// ─── Main ─────────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    printBanner();
    std::signal(SIGINT, signalHandler);

    // Defaults
    int         cameraId   = 0;
    std::string videoPath;
    std::string modelsDir  = "./models";
    float       threshold  = 0.7f;
    std::string savePath;
    bool        noDisplay  = false;

    // Argument parsing
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto nextStr = [&]() -> std::string {
            return (i + 1 < argc) ? argv[++i] : "";
        };
        if      (arg == "--camera")     cameraId  = std::stoi(nextStr());
        else if (arg == "--video")      videoPath = nextStr();
        else if (arg == "--models")     modelsDir = nextStr();
        else if (arg == "--thresh")     threshold = std::stof(nextStr());
        else if (arg == "--save")       savePath  = nextStr();
        else if (arg == "--no-display") noDisplay = true;
        else if (arg == "-h" || arg == "--help") { printUsage(argv[0]); return 0; }
        else { std::cerr << "Unknown flag: " << arg << '\n'; printUsage(argv[0]); return 1; }
    }

    // Build model config
    FaceRecog::ModelConfig cfg;
    cfg.faceDetectorProto    = modelsDir + "/deploy.prototxt";
    cfg.faceDetectorWeights  = modelsDir + "/res10_300x300_ssd_iter_140000.caffemodel";
    cfg.ageProto             = modelsDir + "/age_deploy.prototxt";
    cfg.ageWeights           = modelsDir + "/age_net.caffemodel";
    cfg.genderProto          = modelsDir + "/gender_deploy.prototxt";
    cfg.genderWeights        = modelsDir + "/gender_net.caffemodel";
    cfg.emotionProto         = modelsDir + "/emotion_deploy.prototxt";
    cfg.emotionWeights       = modelsDir + "/emotion_net.caffemodel";
    cfg.faceConfThreshold    = threshold;

    // Open capture
    cv::VideoCapture cap;
    if (!videoPath.empty()) cap.open(videoPath);
    else                     cap.open(cameraId);

    if (!cap.isOpened()) {
        std::cerr << "ERROR: Could not open video source.\n";
        return 1;
    }

    int  frameW  = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int  frameH  = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double srcFPS = cap.get(cv::CAP_PROP_FPS);
    std::cout << "[INFO] Source: " << frameW << "x" << frameH
              << " @ " << srcFPS << " FPS\n";

    // Optional output writer
    cv::VideoWriter writer;
    if (!savePath.empty()) {
        int fourcc = cv::VideoWriter::fourcc('m','p','4','v');
        writer.open(savePath, fourcc, srcFPS, {frameW, frameH});
        if (!writer.isOpened())
            std::cerr << "[WARN] Could not open output file: " << savePath << '\n';
        else
            std::cout << "[INFO] Saving to: " << savePath << '\n';
    }

    // Initialise analyser
    FaceRecog::FaceAnalyzer analyser(cfg);
    std::cout << "[INFO] Models loaded. Press Q or Ctrl-C to quit.\n\n";

    cv::Mat frame;
    while (g_running && cap.read(frame)) {
        if (frame.empty()) break;

        cv::Mat result = analyser.processFrame(frame);

        if (writer.isOpened()) writer.write(result);

        if (!noDisplay) {
            cv::imshow("Face Analysis — press Q to quit", result);
            if ((cv::waitKey(1) & 0xFF) == 'q') break;
        }
    }

    cap.release();
    if (writer.isOpened()) writer.release();
    cv::destroyAllWindows();
    std::cout << "\n[INFO] Exited cleanly.\n";
    return 0;
}
