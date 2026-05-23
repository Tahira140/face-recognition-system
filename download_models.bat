@echo off
echo.
echo ============================================
echo   Face Recognition - Model Downloader
echo   Windows Version
echo ============================================
echo.

set MODELS_DIR=models
if not exist "%MODELS_DIR%" mkdir "%MODELS_DIR%"

echo [1/5] Downloading Face Detector prototxt...
curl -L -o "%MODELS_DIR%\deploy.prototxt" "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
if %errorlevel% neq 0 (echo ERROR: Failed to download deploy.prototxt & pause & exit /b 1)
echo     Done!

echo.
echo [2/5] Downloading Face Detector model (this is large, please wait)...
curl -L -o "%MODELS_DIR%\res10_300x300_ssd_iter_140000.caffemodel" "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
if %errorlevel% neq 0 (echo ERROR: Failed to download face detector model & pause & exit /b 1)
echo     Done!

echo.
echo [3/5] Downloading Age prototxt...
curl -L -o "%MODELS_DIR%\age_deploy.prototxt" "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/age_deploy.prototxt"
if %errorlevel% neq 0 (echo ERROR: Failed to download age_deploy.prototxt & pause & exit /b 1)
echo     Done!

echo.
echo [4/5] Downloading Gender prototxt...
curl -L -o "%MODELS_DIR%\gender_deploy.prototxt" "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/gender_deploy.prototxt"
if %errorlevel% neq 0 (echo ERROR: Failed to download gender_deploy.prototxt & pause & exit /b 1)
echo     Done!

echo.
echo [5/5] Downloading Age + Gender model weights (large files)...
curl -L -o "%MODELS_DIR%\age_net.caffemodel" "https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/age_net.caffemodel"
if %errorlevel% neq 0 (
    echo WARNING: age_net.caffemodel download failed.
    echo Please download manually from:
    echo https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/age_net.caffemodel
    echo and place in the 'models' folder.
)

curl -L -o "%MODELS_DIR%\gender_net.caffemodel" "https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/gender_net.caffemodel"
if %errorlevel% neq 0 (
    echo WARNING: gender_net.caffemodel download failed.
    echo Please download manually from:
    echo https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/gender_net.caffemodel
    echo and place in the 'models' folder.
)

echo.
echo ============================================
echo   Creating placeholder emotion model...
echo ============================================
echo > "%MODELS_DIR%\emotion_deploy.prototxt"
echo > "%MODELS_DIR%\emotion_net.caffemodel"

echo.
echo ============================================
echo   ALL DONE! Models saved in: %MODELS_DIR%\
echo ============================================
echo.
pause
