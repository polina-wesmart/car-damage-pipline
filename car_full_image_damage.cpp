#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

namespace {

const std::set<std::string> kImageExts = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp",
};

const std::set<std::string> kVideoExts = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm",
};

const std::string kDefaultDamageModel =
    "/home/polina/Work/CarDamage/runs/segment/runs/car_damage_seg/"
    "damage_seg_v3_merged_dataset/weights/best.pt";

struct SegmentationInstance {
    cv::Rect2f box;
    std::vector<cv::Point2f> polygon;
    int cls = -1;
    float conf = 0.0f;
};

struct LetterboxResult {
    cv::Mat image;
    float scale = 1.0f;
    int pad_x = 0;
    int pad_y = 0;
    int resized_w = 0;
    int resized_h = 0;
};

struct Args {
    std::string damage_model = kDefaultDamageModel;
    std::string source;
    std::vector<std::string> streams;
    std::string output;
    float damage_conf = 0.20f;
    int damage_imgsz = 1024;
    std::string device = "0";
    float nms_iou = 0.5f;
    int process_every = 5;
};

std::string to_lower(std::string value);

class DamageSegmentor {
public:
    virtual ~DamageSegmentor() = default;

    virtual std::vector<SegmentationInstance> predict(
        const cv::Mat& image,
        float conf,
        int imgsz,
        const std::string& device
    ) = 0;

    virtual const std::unordered_map<int, std::string>& class_names() const = 0;
};

class OnnxDamageSegmentor final : public DamageSegmentor {
public:
    explicit OnnxDamageSegmentor(std::string model_path)
        : model_path_(std::move(model_path)) {
        net_ = cv::dnn::readNet(model_path_);
        if (net_.empty()) {
            throw std::runtime_error("Could not load ONNX model: " + model_path_);
        }
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }

    std::vector<SegmentationInstance> predict(
        const cv::Mat& image,
        float conf,
        int imgsz,
        const std::string& device
    ) override {
        if (image.empty()) {
            return {};
        }

        configure_target(device);

        const LetterboxResult prep = letterbox(image, imgsz);
        cv::Mat blob = cv::dnn::blobFromImage(
            prep.image,
            1.0 / 255.0,
            cv::Size(imgsz, imgsz),
            cv::Scalar(),
            true,
            false
        );

        net_.setInput(blob);

        std::vector<cv::Mat> outputs;
        net_.forward(outputs, net_.getUnconnectedOutLayersNames());
        if (outputs.size() < 2) {
            throw std::runtime_error(
                "Unexpected ONNX output count for damage model: " + std::to_string(outputs.size())
            );
        }

        cv::Mat det_output;
        cv::Mat proto_output;
        for (const auto& output : outputs) {
            if (output.dims == 4) {
                proto_output = output;
            } else if (output.dims == 3 || output.dims == 2) {
                det_output = output;
            }
        }

        if (det_output.empty() || proto_output.empty()) {
            throw std::runtime_error("Could not identify detection and mask outputs in: " + model_path_);
        }

        const cv::Mat detections = detection_rows(det_output);
        const int num_masks = proto_output.size[1];
        const int num_classes = detections.cols - 4 - num_masks;
        if (num_classes <= 0) {
            throw std::runtime_error(
                "Unexpected detection tensor shape for segmentation model: cols=" +
                std::to_string(detections.cols) + ", masks=" + std::to_string(num_masks)
            );
        }

        const int proto_h = proto_output.size[2];
        const int proto_w = proto_output.size[3];
        cv::Mat proto_flat(
            num_masks,
            proto_h * proto_w,
            CV_32F,
            const_cast<float*>(proto_output.ptr<float>())
        );

        std::vector<SegmentationInstance> instances;
        instances.reserve(static_cast<size_t>(detections.rows));

        for (int i = 0; i < detections.rows; ++i) {
            const float* row = detections.ptr<float>(i);

            int best_cls = 0;
            float best_conf = row[4];
            for (int cls = 1; cls < num_classes; ++cls) {
                const float cls_conf = row[4 + cls];
                if (cls_conf > best_conf) {
                    best_conf = cls_conf;
                    best_cls = cls;
                }
            }

            if (best_conf < conf) {
                continue;
            }

            SegmentationInstance inst;
            inst.box = scale_box_to_image(row[0], row[1], row[2], row[3], prep, image.cols, image.rows);
            inst.cls = best_cls;
            inst.conf = best_conf;

            if (inst.box.width <= 1.0f || inst.box.height <= 1.0f) {
                continue;
            }

            cv::Mat coeffs(1, num_masks, CV_32F, const_cast<float*>(row + 4 + num_classes));
            cv::Mat mask_logits = coeffs * proto_flat;
            cv::Mat mask = mask_logits.reshape(1, proto_h).clone();
            sigmoid_inplace(mask);

            cv::resize(mask, mask, cv::Size(imgsz, imgsz), 0.0, 0.0, cv::INTER_LINEAR);
            const cv::Rect content(
                prep.pad_x,
                prep.pad_y,
                std::max(prep.resized_w, 1),
                std::max(prep.resized_h, 1)
            );
            mask = mask(content).clone();
            cv::resize(mask, mask, image.size(), 0.0, 0.0, cv::INTER_LINEAR);

            if (!extract_polygon(mask, inst.box, inst.polygon)) {
                continue;
            }

            instances.push_back(std::move(inst));
        }

        return instances;
    }

    const std::unordered_map<int, std::string>& class_names() const override {
        return names_;
    }

private:
    static LetterboxResult letterbox(const cv::Mat& image, int imgsz) {
        const float scale = std::min(
            imgsz / static_cast<float>(image.cols),
            imgsz / static_cast<float>(image.rows)
        );
        const int resized_w = std::max(1, static_cast<int>(std::round(image.cols * scale)));
        const int resized_h = std::max(1, static_cast<int>(std::round(image.rows * scale)));
        const int pad_x = (imgsz - resized_w) / 2;
        const int pad_y = (imgsz - resized_h) / 2;

        cv::Mat resized;
        cv::resize(image, resized, cv::Size(resized_w, resized_h), 0.0, 0.0, cv::INTER_LINEAR);

        cv::Mat canvas(imgsz, imgsz, image.type(), cv::Scalar(114, 114, 114));
        resized.copyTo(canvas(cv::Rect(pad_x, pad_y, resized_w, resized_h)));

        LetterboxResult out;
        out.image = std::move(canvas);
        out.scale = scale;
        out.pad_x = pad_x;
        out.pad_y = pad_y;
        out.resized_w = resized_w;
        out.resized_h = resized_h;
        return out;
    }

    static cv::Mat detection_rows(const cv::Mat& det_output) {
        if (det_output.dims == 2) {
            return det_output.clone();
        }

        if (det_output.dims != 3 || det_output.size[0] != 1) {
            throw std::runtime_error("Unsupported detection tensor rank for ONNX segmentation output");
        }

        const int dim1 = det_output.size[1];
        const int dim2 = det_output.size[2];
        float* base = const_cast<float*>(det_output.ptr<float>());

        if (dim1 <= dim2) {
            cv::Mat transposed;
            cv::transpose(cv::Mat(dim1, dim2, CV_32F, base), transposed);
            return transposed;
        }

        return cv::Mat(dim1, dim2, CV_32F, base).clone();
    }

    static cv::Rect2f scale_box_to_image(
        float cx,
        float cy,
        float w,
        float h,
        const LetterboxResult& prep,
        int image_w,
        int image_h
    ) {
        float x1 = (cx - 0.5f * w - prep.pad_x) / prep.scale;
        float y1 = (cy - 0.5f * h - prep.pad_y) / prep.scale;
        float x2 = (cx + 0.5f * w - prep.pad_x) / prep.scale;
        float y2 = (cy + 0.5f * h - prep.pad_y) / prep.scale;

        x1 = std::clamp(x1, 0.0f, static_cast<float>(image_w - 1));
        y1 = std::clamp(y1, 0.0f, static_cast<float>(image_h - 1));
        x2 = std::clamp(x2, 0.0f, static_cast<float>(image_w - 1));
        y2 = std::clamp(y2, 0.0f, static_cast<float>(image_h - 1));

        return cv::Rect2f(x1, y1, std::max(0.0f, x2 - x1), std::max(0.0f, y2 - y1));
    }

    static void sigmoid_inplace(cv::Mat& mat) {
        for (int y = 0; y < mat.rows; ++y) {
            float* row = mat.ptr<float>(y);
            for (int x = 0; x < mat.cols; ++x) {
                row[x] = 1.0f / (1.0f + std::exp(-row[x]));
            }
        }
    }

    static bool extract_polygon(
        const cv::Mat& mask,
        const cv::Rect2f& box,
        std::vector<cv::Point2f>& polygon
    ) {
        const int x1 = std::clamp(static_cast<int>(std::floor(box.x)), 0, mask.cols - 1);
        const int y1 = std::clamp(static_cast<int>(std::floor(box.y)), 0, mask.rows - 1);
        const int x2 = std::clamp(static_cast<int>(std::ceil(box.x + box.width)), 0, mask.cols);
        const int y2 = std::clamp(static_cast<int>(std::ceil(box.y + box.height)), 0, mask.rows);

        if (x2 <= x1 || y2 <= y1) {
            return false;
        }

        cv::Mat roi = mask(cv::Rect(x1, y1, x2 - x1, y2 - y1)).clone();
        cv::Mat binary;
        cv::threshold(roi, binary, 0.5, 255.0, cv::THRESH_BINARY);
        binary.convertTo(binary, CV_8U);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        if (contours.empty()) {
            return false;
        }

        auto best_it = std::max_element(
            contours.begin(),
            contours.end(),
            [](const auto& lhs, const auto& rhs) {
                return cv::contourArea(lhs) < cv::contourArea(rhs);
            }
        );

        if (best_it == contours.end() || best_it->size() < 3) {
            return false;
        }

        std::vector<cv::Point> simplified;
        cv::approxPolyDP(*best_it, simplified, 2.0, true);
        if (simplified.size() < 3) {
            simplified = *best_it;
        }
        if (simplified.size() < 3) {
            return false;
        }

        polygon.clear();
        polygon.reserve(simplified.size());
        for (const auto& pt : simplified) {
            polygon.emplace_back(
                static_cast<float>(pt.x + x1),
                static_cast<float>(pt.y + y1)
            );
        }
        return true;
    }

    void configure_target(const std::string& device) {
        const std::string normalized = to_lower(device);
        if (normalized == configured_device_) {
            return;
        }

        configured_device_ = normalized;
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }

    std::string model_path_;
    cv::dnn::Net net_;
    std::string configured_device_ = "cpu";
    std::unordered_map<int, std::string> names_ = {
        {0, "damage"},
    };
};

std::string to_lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

bool has_ext(const fs::path& path, const std::set<std::string>& exts) {
    return exts.count(to_lower(path.extension().string())) > 0;
}

fs::path expand_user_path(const std::string& raw_path) {
    if (raw_path.empty() || raw_path[0] != '~') {
        return fs::path(raw_path);
    }

    const char* home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') {
        return fs::path(raw_path);
    }

    if (raw_path == "~") {
        return fs::path(home);
    }

    if (raw_path.size() >= 2 && raw_path[1] == '/') {
        return fs::path(home) / raw_path.substr(2);
    }

    return fs::path(raw_path);
}

float box_iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width, b.x + b.width);
    const float y2 = std::min(a.y + a.height, b.y + b.height);

    const float inter_w = std::max(0.0f, x2 - x1);
    const float inter_h = std::max(0.0f, y2 - y1);
    const float inter = inter_w * inter_h;

    const float area_a = std::max(0.0f, a.width) * std::max(0.0f, a.height);
    const float area_b = std::max(0.0f, b.width) * std::max(0.0f, b.height);
    const float uni = area_a + area_b - inter;

    return uni > 0.0f ? inter / uni : 0.0f;
}

std::vector<SegmentationInstance> nms_instances(
    std::vector<SegmentationInstance> instances,
    float iou_thr = 0.5f
) {
    std::sort(instances.begin(), instances.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.conf > rhs.conf;
    });

    std::vector<SegmentationInstance> kept;
    std::vector<bool> removed(instances.size(), false);

    for (size_t i = 0; i < instances.size(); ++i) {
        if (removed[i]) {
            continue;
        }

        kept.push_back(instances[i]);

        for (size_t j = i + 1; j < instances.size(); ++j) {
            if (!removed[j] && box_iou(instances[i].box, instances[j].box) >= iou_thr) {
                removed[j] = true;
            }
        }
    }

    return kept;
}

std::vector<SegmentationInstance> predict_damage_on_image(
    DamageSegmentor& damage_model,
    const cv::Mat& image,
    float conf = 0.20f,
    int imgsz = 1024,
    const std::string& device = "0"
) {
    auto instances = damage_model.predict(image, conf, imgsz, device);
    const double img_area = static_cast<double>(image.rows) * image.cols;

    std::vector<SegmentationInstance> filtered;
    filtered.reserve(instances.size());

    for (auto& inst : instances) {
        if (inst.polygon.size() < 3) {
            continue;
        }

        const double poly_area = std::abs(cv::contourArea(inst.polygon));
        const double area_ratio = img_area > 0.0 ? poly_area / img_area : 0.0;

        if (area_ratio > 0.95 || area_ratio < 0.00005) {
            continue;
        }

        filtered.push_back(std::move(inst));
    }

    return filtered;
}

cv::Mat draw_result(
    const cv::Mat& image,
    const std::vector<SegmentationInstance>& instances,
    const std::unordered_map<int, std::string>* names = nullptr
) {
    cv::Mat vis = image.clone();
    cv::Mat overlay = vis.clone();

    for (const auto& inst : instances) {
        std::vector<cv::Point> poly;
        poly.reserve(inst.polygon.size());
        for (const auto& pt : inst.polygon) {
            poly.emplace_back(static_cast<int>(pt.x), static_cast<int>(pt.y));
        }

        const cv::Scalar color(0, 0, 255);
        const cv::Rect box(
            static_cast<int>(inst.box.x),
            static_cast<int>(inst.box.y),
            static_cast<int>(inst.box.width),
            static_cast<int>(inst.box.height)
        );

        const std::vector<std::vector<cv::Point>> polys = {poly};
        cv::fillPoly(overlay, polys, color);
        cv::polylines(vis, polys, true, color, 2);
        cv::rectangle(vis, box, color, 2);

        std::string label = std::to_string(inst.cls);
        if (names != nullptr) {
            const auto it = names->find(inst.cls);
            if (it != names->end()) {
                label = it->second;
            }
        }

        std::ostringstream text;
        text << label << ' ' << std::fixed << std::setprecision(2) << inst.conf;
        cv::putText(
            vis,
            text.str(),
            cv::Point(box.x, std::max(20, box.y - 8)),
            cv::FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv::LINE_AA
        );
    }

    cv::addWeighted(overlay, 0.25, vis, 0.75, 0.0, vis);
    return vis;
}

void save_yolo_seg_labels(
    const fs::path& label_path,
    const std::vector<SegmentationInstance>& instances,
    int img_w,
    int img_h,
    bool one_class = true
) {
    std::ofstream out(label_path);
    if (!out) {
        throw std::runtime_error("Could not write labels to: " + label_path.string());
    }

    for (const auto& inst : instances) {
        if (inst.polygon.size() < 3) {
            continue;
        }

        out << (one_class ? 0 : inst.cls);
        for (const auto& pt : inst.polygon) {
            const float x = std::clamp(pt.x / static_cast<float>(img_w), 0.0f, 1.0f);
            const float y = std::clamp(pt.y / static_cast<float>(img_h), 0.0f, 1.0f);
            out << ' ' << std::fixed << std::setprecision(6) << x
                << ' ' << std::fixed << std::setprecision(6) << y;
        }
        out << '\n';
    }
}

void process_image(
    const fs::path& image_path,
    DamageSegmentor& damage_model,
    const fs::path& output_dir,
    float damage_conf,
    int damage_imgsz,
    const std::string& device,
    float nms_iou
) {
    cv::Mat image = cv::imread(image_path.string());
    if (image.empty()) {
        std::cerr << "Could not read: " << image_path << '\n';
        return;
    }

    auto instances = predict_damage_on_image(
        damage_model, image, damage_conf, damage_imgsz, device
    );
    instances = nms_instances(std::move(instances), nms_iou);

    const cv::Mat vis = draw_result(image, instances, &damage_model.class_names());

    const fs::path out_img = output_dir / "visualization" / image_path.filename();
    const fs::path out_lbl = output_dir / "labels" / (image_path.stem().string() + ".txt");
    const fs::path out_original = output_dir / "images" / image_path.filename();

    cv::imwrite(out_img.string(), vis);
    cv::imwrite(out_original.string(), image);
    save_yolo_seg_labels(out_lbl, instances, image.cols, image.rows, true);

    std::cout << image_path.filename().string() << ": damages=" << instances.size() << '\n';
}

void process_video(
    const fs::path& video_path,
    DamageSegmentor& damage_model,
    const fs::path& output_dir,
    float damage_conf,
    int damage_imgsz,
    const std::string& device,
    float nms_iou,
    int process_every_n_frames = 5
) {
    cv::VideoCapture cap(video_path.string());
    if (!cap.isOpened()) {
        std::cerr << "Could not open video: " << video_path << '\n';
        return;
    }

    const double fps = cap.get(cv::CAP_PROP_FPS);
    const int w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

    const fs::path vis_dir = output_dir / "visualization_videos";
    const fs::path labels_dir = output_dir / "labels" / video_path.stem();
    const fs::path frames_dir = output_dir / "frames" / video_path.stem();

    fs::create_directories(vis_dir);
    fs::create_directories(labels_dir);
    fs::create_directories(frames_dir);

    const fs::path out_video_path = vis_dir / (video_path.stem().string() + "_damage.mp4");
    cv::VideoWriter writer(
        out_video_path.string(),
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        cv::Size(w, h)
    );

    int frame_id = 0;
    cv::Mat last_vis;

    while (true) {
        cv::Mat frame;
        if (!cap.read(frame)) {
            break;
        }

        cv::Mat vis;
        if (frame_id % process_every_n_frames == 0) {
            auto instances = predict_damage_on_image(
                damage_model, frame, damage_conf, damage_imgsz, device
            );
            instances = nms_instances(std::move(instances), nms_iou);
            vis = draw_result(frame, instances, &damage_model.class_names());

            std::ostringstream frame_name;
            std::ostringstream label_name;
            frame_name << "frame_" << std::setw(6) << std::setfill('0') << frame_id << ".jpg";
            label_name << "frame_" << std::setw(6) << std::setfill('0') << frame_id << ".txt";

            cv::imwrite((frames_dir / frame_name.str()).string(), frame);
            save_yolo_seg_labels(labels_dir / label_name.str(), instances, w, h, true);

            last_vis = vis.clone();
            std::cout << video_path.filename().string() << " frame " << frame_id
                      << ": " << instances.size() << " damages\n";
        } else {
            vis = last_vis.empty() ? frame : last_vis;
        }

        writer.write(vis);
        ++frame_id;
    }

    cap.release();
    writer.release();
    std::cout << "Saved video: " << out_video_path << '\n';
}

void process_stream(
    const std::string& stream_url,
    DamageSegmentor& damage_model,
    const fs::path& output_dir,
    float damage_conf,
    int damage_imgsz,
    const std::string& device,
    float nms_iou,
    int process_every_n_frames = 5
) {
    cv::VideoCapture cap(stream_url);
    if (!cap.isOpened()) {
        std::cerr << "Could not open stream: " << stream_url << '\n';
        return;
    }

    int frame_id = 0;
    cv::Mat last_vis;

    while (true) {
        cv::Mat frame;
        if (!cap.read(frame)) {
            std::cerr << "Lost stream, reconnecting...\n";
            cap.release();
            cap.open(stream_url);
            continue;
        }

        cv::Mat vis;
        if (frame_id % process_every_n_frames == 0) {
            auto instances = predict_damage_on_image(
                damage_model, frame, damage_conf, damage_imgsz, device
            );
            instances = nms_instances(std::move(instances), nms_iou);
            vis = draw_result(frame, instances, &damage_model.class_names());
            last_vis = vis.clone();

            std::ostringstream stream_name;
            stream_name << "latest_stream_result_" << frame_id << ".jpg";
            cv::imwrite((output_dir / stream_name.str()).string(), vis);
            std::cout << "frame=" << frame_id << ", damages=" << instances.size() << '\n';
        } else {
            vis = last_vis.empty() ? frame : last_vis;
        }

        ++frame_id;
    }
}

void print_usage() {
    std::cout
        << "Usage: car_full_image_damage_cpp [--damage-model <path>] --output <dir> "
        << "[--source <path> | --stream <url> ...] [options]\n";
}

Args parse_args(int argc, char** argv) {
    Args args;

    auto require_value = [&](int& i, const std::string& flag) -> std::string {
        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing value for " + flag);
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--damage-model") {
            args.damage_model = require_value(i, arg);
        } else if (arg == "--source") {
            args.source = require_value(i, arg);
        } else if (arg == "--stream") {
            args.streams.push_back(require_value(i, arg));
        } else if (arg == "--output") {
            args.output = require_value(i, arg);
        } else if (arg == "--damage-conf") {
            args.damage_conf = std::stof(require_value(i, arg));
        } else if (arg == "--damage-imgsz") {
            args.damage_imgsz = std::stoi(require_value(i, arg));
        } else if (arg == "--device") {
            args.device = require_value(i, arg);
        } else if (arg == "--nms-iou") {
            args.nms_iou = std::stof(require_value(i, arg));
        } else if (arg == "--process-every") {
            args.process_every = std::stoi(require_value(i, arg));
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }

    if (args.output.empty()) {
        throw std::invalid_argument("--output is required");
    }
    if (args.source.empty() && args.streams.empty()) {
        throw std::invalid_argument("Provide either --source or at least one --stream");
    }
    if (!args.source.empty() && !args.streams.empty()) {
        throw std::invalid_argument("Use either --source or --stream, not both");
    }

    return args;
}

std::vector<fs::path> collect_paths(const fs::path& source, const std::set<std::string>& exts) {
    std::vector<fs::path> paths;

    if (fs::is_regular_file(source)) {
        if (has_ext(source, exts)) {
            paths.push_back(source);
        }
        return paths;
    }

    for (const auto& entry : fs::recursive_directory_iterator(source)) {
        if (entry.is_regular_file() && has_ext(entry.path(), exts)) {
            paths.push_back(entry.path());
        }
    }

    return paths;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        const fs::path output_dir = expand_user_path(args.output);
        fs::create_directories(output_dir);

        const std::string model_path = expand_user_path(args.damage_model).string();

        if (!args.streams.empty()) {
            std::mutex error_mutex;
            std::vector<std::string> errors;
            std::vector<std::thread> workers;
            workers.reserve(args.streams.size());

            for (size_t idx = 0; idx < args.streams.size(); ++idx) {
                const std::string stream_url = args.streams[idx];
                const fs::path stream_output_dir = output_dir / ("stream_" + std::to_string(idx + 1));
                fs::create_directories(stream_output_dir);

                workers.emplace_back([&, idx, stream_url, stream_output_dir]() {
                    try {
                        OnnxDamageSegmentor damage_model(model_path);
                        process_stream(
                            stream_url,
                            damage_model,
                            stream_output_dir,
                            args.damage_conf,
                            args.damage_imgsz,
                            args.device,
                            args.nms_iou,
                            args.process_every
                        );
                    } catch (const std::exception& ex) {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        errors.push_back(
                            "stream_" + std::to_string(idx + 1) + " (" + stream_url + "): " + ex.what()
                        );
                    }
                });
            }

            for (auto& worker : workers) {
                worker.join();
            }

            if (!errors.empty()) {
                std::ostringstream joined;
                for (size_t i = 0; i < errors.size(); ++i) {
                    if (i > 0) {
                        joined << '\n';
                    }
                    joined << errors[i];
                }
                throw std::runtime_error(joined.str());
            }
            return 0;
        }

        OnnxDamageSegmentor damage_model(model_path);

        const fs::path source = expand_user_path(args.source);
        if (!fs::exists(source)) {
            throw std::invalid_argument("Source does not exist: " + source.string());
        }
        if (fs::is_regular_file(source) &&
            !has_ext(source, kImageExts) &&
            !has_ext(source, kVideoExts)) {
            throw std::invalid_argument("Unsupported file type: " + source.string());
        }

        fs::create_directories(output_dir / "images");
        fs::create_directories(output_dir / "labels");
        fs::create_directories(output_dir / "visualization");

        const auto image_paths = collect_paths(source, kImageExts);
        const auto video_paths = collect_paths(source, kVideoExts);

        std::cout << "Found images: " << image_paths.size() << '\n';
        std::cout << "Found videos: " << video_paths.size() << '\n';

        for (const auto& image_path : image_paths) {
            process_image(
                image_path,
                damage_model,
                output_dir,
                args.damage_conf,
                args.damage_imgsz,
                args.device,
                args.nms_iou
            );
        }

        for (const auto& video_path : video_paths) {
            process_video(
                video_path,
                damage_model,
                output_dir,
                args.damage_conf,
                args.damage_imgsz,
                args.device,
                args.nms_iou,
                args.process_every
            );
        }
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }

    return 0;
}
