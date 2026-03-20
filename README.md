# Motion Heatmap Pro

A professional computer vision tool built with OpenCV to generate high-quality motion heatmaps from video feeds. Features multi-zone analytics, GDPR-compliant privacy blurring, and a minimalist web dashboard.

## 📁 Project Structure

- **`/app`**: Core Python logic (`motion_heatmap.py`).
- **`/dashboard`**: Professional light-mode web dashboard for visual analytics.
- **`/data`**: Input and output directories for video and logs.
- **`/tests`**: Scripts for generating dummy data and verifying pipelines.

## 🚀 Getting Started

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate a Heatmap**:
   ```bash
   python app/motion_heatmap.py --input data/input/video.mp4 --output data/output/heatmap.mp4 --no-decay --colormap JET
   ```

3. **View Dashboard**:
   - Open `dashboard/index.html` in your browser.
   - Import the `_data.json` file from the `data/output/` directory.

## ✨ Advanced Features
- **Privacy Blurring**: Automatically blurs faces for GDPR compliance.
- **Dwell-time Mapping**: Visualize where flow stagnates or lingers.
- **Multi-Zone Logging**: Automatic motion counting for custom defined zones.
- **Colormap Selection**: Choose from JET, HOT, SUMMER, and more.
