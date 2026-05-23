#include "FaceAnalyzer.hpp"
#include <algorithm>
#include <stdexcept>

namespace FaceRecog {

// ─── Static label tables ──────────────────────────────────────────────────────
const std::vector<std::string> AgeGenderClassifier::AGE_BUCKETS = {
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)"
};
const std::vector<std::string> AgeGenderClassifier::GENDER_LIST  = {"Male", "Female"};
const std::vector<std::string> EmotionClassifier::EMOTION_LABELS = {
    "Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"
};

// ─── FaceDetector ────────────────────────────────────────────────────────────
FaceDetector::FaceDetector(const ModelConfig& cfg) : cfg_(cfg) {
    net_ = cv::dnn::readNetFromCaffe(cfg.faceDetectorProto, cfg.faceDetectorWeights);
    if (net_.empty())
        throw std::runtime_error("Failed to load face detection model.");
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}

std::vector<FaceData> FaceDetector::detect(const cv::Mat& frame) {
    cv::Mat blob = cv::dnn::blobFromImage(
        frame, 1.0, cfg_.inputSize,
        cv::Scalar(104.0, 177.0, 123.0), false, false
    );
    net_.setInput(blob);
    cv::Mat detections = net_.forward();

    // detections shape: [1,1,N,7]
    cv::Mat det = detections.reshape(1, static_cast<int>(detections.total() / 7));

    std::vector<FaceData> faces;
    const int h = frame.rows, w = frame.cols;

    for (int i = 0; i < det.rows; ++i) {
        float conf = det.at<float>(i, 2);
        if (conf < cfg_.faceConfThreshold) continue;

        int x1 = static_cast<int>(det.at<float>(i, 3) * w);
        int y1 = static_cast<int>(det.at<float>(i, 4) * h);
        int x2 = static_cast<int>(det.at<float>(i, 5) * w);
        int y2 = static_cast<int>(det.at<float>(i, 6) * h);

        // Clamp to frame
        x1 = std::clamp(x1, 0, w - 1);
        y1 = std::clamp(y1, 0, h - 1);
        x2 = std::clamp(x2, 0, w - 1);
        y2 = std::clamp(y2, 0, h - 1);

        if (x2 <= x1 || y2 <= y1) continue;

        FaceData fd;
        fd.confidence = conf;
        fd.bbox       = cv::Rect(x1, y1, x2 - x1, y2 - y1);
        faces.push_back(fd);
    }

    applyNMS(faces);
    return faces;
}

void FaceDetector::applyNMS(std::vector<FaceData>& faces) {
    if (faces.empty()) return;
    std::vector<cv::Rect>  boxes;
    std::vector<float>     scores;
    for (auto& f : faces) { boxes.push_back(f.bbox); scores.push_back(f.confidence); }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, scores, cfg_.faceConfThreshold, cfg_.nmsThreshold, indices);

    std::vector<FaceData> kept;
    kept.reserve(indices.size());
    for (int idx : indices) kept.push_back(faces[idx]);
    faces = std::move(kept);
}

// ─── AgeGenderClassifier ─────────────────────────────────────────────────────
AgeGenderClassifier::AgeGenderClassifier(const ModelConfig& cfg) {
    ageNet_    = cv::dnn::readNetFromCaffe(cfg.ageProto,    cfg.ageWeights);
    genderNet_ = cv::dnn::readNetFromCaffe(cfg.genderProto, cfg.genderWeights);
    if (ageNet_.empty() || genderNet_.empty())
        throw std::runtime_error("Failed to load age/gender models.");
}

cv::Mat AgeGenderClassifier::preprocess(const cv::Mat& face) {
    cv::Mat resized;
    cv::resize(face, resized, {227, 227});
    return cv::dnn::blobFromImage(
        resized, 1.0, {227, 227},
        cv::Scalar(78.4263377603, 87.7689143744, 114.895847746),
        false, false
    );
}

void AgeGenderClassifier::classify(const cv::Mat& frame, FaceData& fd) {
    // Add padding to face crop for better accuracy
    const int pad = 20;
    cv::Rect padded(
        std::max(0, fd.bbox.x - pad),
        std::max(0, fd.bbox.y - pad),
        std::min(frame.cols - fd.bbox.x + pad, fd.bbox.width  + 2 * pad),
        std::min(frame.rows - fd.bbox.y + pad, fd.bbox.height + 2 * pad)
    );
    cv::Mat face = frame(padded);
    cv::Mat blob = preprocess(face);

    // Gender
    genderNet_.setInput(blob);
    cv::Mat gProb = genderNet_.forward();
    cv::Point gMaxLoc;
    double gMaxVal;
    cv::minMaxLoc(gProb.reshape(1, 1), nullptr, &gMaxVal, nullptr, &gMaxLoc);
    fd.gender           = GENDER_LIST[gMaxLoc.x];
    fd.genderConfidence = static_cast<float>(gMaxVal);

    // Age
    ageNet_.setInput(blob);
    cv::Mat aProb = ageNet_.forward();
    cv::Point aMaxLoc;
    cv::minMaxLoc(aProb.reshape(1, 1), nullptr, nullptr, nullptr, &aMaxLoc);
    std::string bucket = AGE_BUCKETS[aMaxLoc.x];
    // parse e.g. "(25-32)"
    sscanf(bucket.c_str(), "(%d-%d)", &fd.ageLow, &fd.ageHigh);
}

// ─── EmotionClassifier ───────────────────────────────────────────────────────
EmotionClassifier::EmotionClassifier(const ModelConfig& cfg) {
    net_ = cv::dnn::readNetFromCaffe(cfg.emotionProto, cfg.emotionWeights);
    if (net_.empty())
        throw std::runtime_error("Failed to load emotion model.");
}

void EmotionClassifier::classify(const cv::Mat& grayFace, FaceData& fd) {
    cv::Mat resized;
    cv::resize(grayFace, resized, {64, 64});
    cv::Mat blob = cv::dnn::blobFromImage(
        resized, 1.0 / 255.0, {64, 64}, cv::Scalar(0), false, false
    );
    net_.setInput(blob);
    cv::Mat prob = net_.forward();

    cv::Point maxLoc;
    double maxVal;
    cv::minMaxLoc(prob.reshape(1, 1), nullptr, &maxVal, nullptr, &maxLoc);
    fd.emotion           = EMOTION_LABELS[maxLoc.x];
    fd.emotionConfidence = static_cast<float>(maxVal);
}

// ─── FaceAnalyzer ────────────────────────────────────────────────────────────
FaceAnalyzer::FaceAnalyzer(const ModelConfig& cfg)
    : detector_(cfg), ageGender_(cfg), emotion_(cfg),
      lastTick_(cv::getTickCount()) {}

std::vector<FaceData> FaceAnalyzer::analyze(const cv::Mat& frame) {
    auto faces = detector_.detect(frame);
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

    for (auto& fd : faces) {
        ageGender_.classify(frame, fd);
        cv::Mat grayFace = gray(fd.bbox);
        emotion_.classify(grayFace, fd);
    }
    updateFPS();
    return faces;
}

cv::Mat FaceAnalyzer::processFrame(const cv::Mat& frame) {
    cv::Mat out = frame.clone();
    auto faces  = analyze(frame);
    drawOverlay(out, faces);
    return out;
}

cv::Scalar FaceAnalyzer::emotionColor(const std::string& e) {
    static const std::map<std::string, cv::Scalar> COLOR_MAP = {
        {"Happy",    {0,   255,  255}},
        {"Sad",      {255, 100,  0  }},
        {"Angry",    {0,   0,    255}},
        {"Surprise", {0,   255,  0  }},
        {"Fear",     {200, 0,    200}},
        {"Disgust",  {0,   128,  0  }},
        {"Neutral",  {200, 200,  200}},
    };
    auto it = COLOR_MAP.find(e);
    return (it != COLOR_MAP.end()) ? it->second : cv::Scalar(255, 255, 255);
}

void FaceAnalyzer::drawOverlay(cv::Mat& frame, const std::vector<FaceData>& faces) {
    for (const auto& fd : faces) {
        cv::Scalar color = emotionColor(fd.emotion);

        // Bounding box
        cv::rectangle(frame, fd.bbox, color, 2);

        // Corner accents
        int len = 15;
        auto& r = fd.bbox;
        cv::line(frame, r.tl(),                  r.tl() + cv::Point(len,  0),   color, 3);
        cv::line(frame, r.tl(),                  r.tl() + cv::Point(0,    len), color, 3);
        cv::line(frame, r.tl() + cv::Point(r.width, 0),
                        r.tl() + cv::Point(r.width - len, 0),                   color, 3);
        cv::line(frame, r.tl() + cv::Point(r.width, 0),
                        r.tl() + cv::Point(r.width, len),                       color, 3);
        cv::line(frame, r.br(),                  r.br() + cv::Point(-len, 0),   color, 3);
        cv::line(frame, r.br(),                  r.br() + cv::Point(0,   -len), color, 3);

        // Label background
        std::string label = fd.gender + " | " +
                            std::to_string(fd.ageLow) + "-" + std::to_string(fd.ageHigh) + " | " +
                            fd.emotion;

        int baseline    = 0;
        cv::Size txtSz  = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &baseline);
        cv::Point origin(fd.bbox.x, fd.bbox.y - 8);
        cv::rectangle(frame,
            origin + cv::Point(0, baseline),
            origin + cv::Point(txtSz.width, -txtSz.height - 4),
            color, cv::FILLED
        );
        cv::putText(frame, label, origin,
            cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }

    // FPS counter
    std::string fpsStr = "FPS: " + std::to_string(static_cast<int>(fps_));
    cv::putText(frame, fpsStr, {10, 30},
        cv::FONT_HERSHEY_SIMPLEX, 0.8, {0, 255, 0}, 2, cv::LINE_AA);

    // Face count
    std::string cntStr = "Faces: " + std::to_string(faces.size());
    cv::putText(frame, cntStr, {10, 60},
        cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 200, 255}, 2, cv::LINE_AA);
}

void FaceAnalyzer::updateFPS() {
    int64 now   = cv::getTickCount();
    double diff = static_cast<double>(now - lastTick_) / cv::getTickFrequency();
    fps_        = 0.9 * fps_ + 0.1 * (1.0 / diff);   // EMA smoothing
    lastTick_   = now;
}

} // namespace FaceRecog
