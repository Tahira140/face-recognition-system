#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>
#include <map>

namespace FaceRecog {

struct FaceData {
    cv::Rect bbox;
    float confidence;
    std::string gender;
    float genderConfidence;
    int ageLow;
    int ageHigh;
    std::string emotion;
    float emotionConfidence;
    std::vector<cv::Point2f> landmarks;
};

struct ModelConfig {
    std::string faceDetectorProto;
    std::string faceDetectorWeights;
    std::string ageProto;
    std::string ageWeights;
    std::string genderProto;
    std::string genderWeights;
    std::string emotionProto;
    std::string emotionWeights;
    float faceConfThreshold = 0.7f;
    float nmsThreshold      = 0.3f;
    cv::Size inputSize      = {300, 300};
};

// ─── FaceDetector ────────────────────────────────────────────────────────────
class FaceDetector {
public:
    explicit FaceDetector(const ModelConfig& cfg);
    std::vector<FaceData> detect(const cv::Mat& frame);

private:
    cv::dnn::Net net_;
    ModelConfig  cfg_;
    void applyNMS(std::vector<FaceData>& faces);
};

// ─── AgeGenderClassifier ─────────────────────────────────────────────────────
class AgeGenderClassifier {
public:
    AgeGenderClassifier(const ModelConfig& cfg);
    void classify(const cv::Mat& frame, FaceData& face);

private:
    cv::dnn::Net ageNet_;
    cv::dnn::Net genderNet_;

    static const std::vector<std::string> AGE_BUCKETS;
    static const std::vector<std::string> GENDER_LIST;
    cv::Mat preprocess(const cv::Mat& face);
};

// ─── EmotionClassifier ───────────────────────────────────────────────────────
class EmotionClassifier {
public:
    explicit EmotionClassifier(const ModelConfig& cfg);
    void classify(const cv::Mat& grayFace, FaceData& face);

private:
    cv::dnn::Net net_;
    static const std::vector<std::string> EMOTION_LABELS;
};

// ─── FaceAnalyzer (Facade) ───────────────────────────────────────────────────
class FaceAnalyzer {
public:
    explicit FaceAnalyzer(const ModelConfig& cfg);

    // Process a single frame, returns annotated frame
    cv::Mat processFrame(const cv::Mat& frame);

    // Raw analysis — fills face data without drawing
    std::vector<FaceData> analyze(const cv::Mat& frame);

    // Draw rich overlay on frame
    void drawOverlay(cv::Mat& frame, const std::vector<FaceData>& faces);

    // FPS tracking
    double getFPS() const { return fps_; }

private:
    FaceDetector        detector_;
    AgeGenderClassifier ageGender_;
    EmotionClassifier   emotion_;
    double              fps_ = 0.0;
    int64               lastTick_;

    void updateFPS();
    cv::Scalar emotionColor(const std::string& emotion);
};

} // namespace FaceRecog
