# 🏥 Medical AI System - EyeRa

## Advanced Fundus Image Analysis for Eye Disease Detection

A comprehensive medical AI system for detecting diabetic retinopathy, glaucoma, and retinal vascular occlusion from fundus images using state-of-the-art deep learning models.

![Medical AI System](https://img.shields.io/badge/Medical%20AI-Eye%20Disease%20Detection-blue)
![Flask](https://img.shields.io/badge/Flask-2.3.0-green)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0.0-orange)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-red)

## 🎯 Key Features

### 🔬 Multi-Model AI Detection
- **Diabetic Retinopathy (DR)**: 5-class classification (No DR, Mild, Moderate, Severe, Proliferative)
- **Glaucoma**: Binary classification (No Glaucoma, Glaucoma)
- **Retinal Vascular Occlusion**: 4-class classification (BRVO, CRVO, Normal, RAO)

### 🖥️ User-Friendly Web Interface
- Modern, responsive web design with drag-and-drop functionality
- Real-time image preview and analysis
- Confidence scores and detailed predictions
- Mobile-friendly interface

### 🧠 Advanced AI Models
- **ONNX Runtime** for optimized DR detection
- **PyTorch ResNet50** for glaucoma detection
- **PyTorch EfficientNet-B0** for retinal disease classification

### 🔧 Standardized Preprocessing Pipeline
- RGB format conversion
- Model-specific input sizing
- ImageNet normalization for PyTorch models
- High-quality LANCZOS resampling

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (optional, for faster inference)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/medical-ai-system.git
   cd medical-ai-system
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download pre-trained models**
   Create a `models/` directory and place your trained models:
   ```
   models/
   ├── dr_model.onnx          # Diabetic Retinopathy model
   ├── glaucoma.pth           # Glaucoma detection model
   └── retina.pth             # Retinal disease model
   ```

4. **Run the application**
   ```bash
   python main_app.py
   ```

5. **Access the web interface**
   Open your browser and go to: `http://127.0.0.1:5000`

## 📊 Model Architecture

### Diabetic Retinopathy Detection
- **Framework**: ONNX Runtime
- **Input Size**: 456×456 pixels
- **Classes**: 5 (No DR, Mild DR, Moderate DR, Severe DR, Proliferative DR)
- **Format**: Numpy array with normalized pixels

### Glaucoma Detection
- **Framework**: PyTorch
- **Architecture**: ResNet50
- **Input Size**: 224×224 pixels
- **Classes**: 2 (No Glaucoma, Glaucoma)
- **Preprocessing**: ImageNet normalization

### Retinal Vascular Occlusion
- **Framework**: PyTorch
- **Architecture**: EfficientNet-B0
- **Input Size**: 456×456 pixels
- **Classes**: 4 (BRVO, CRVO, Normal, RAO)
- **Preprocessing**: ImageNet normalization

## 🛠️ API Endpoints

### Health Check
```http
GET /health
```
Returns system health status and model loading information.

### Single Model Prediction
```http
POST /predict/{model_type}
```
- `model_type`: `dr`, `glaucoma`, or `retina`
- Body: Multipart form data with image file

### All Models Prediction
```http
POST /predict/all
```
Runs all three models on the uploaded image.

### Preprocessing Information
```http
GET /preprocessing-info
```
Returns detailed information about the standardized preprocessing pipeline.

## 📝 Usage Examples

### Using the Web Interface
1. Navigate to `http://127.0.0.1:5000`
2. Select your desired model(s)
3. Upload a fundus image via drag-and-drop or file browser
4. Click "Analyze Image" to get predictions
5. View results with confidence scores

### Using the API
```python
import requests

# Single model prediction
with open('fundus_image.jpg', 'rb') as f:
    response = requests.post(
        'http://127.0.0.1:5000/predict/dr',
        files={'file': f}
    )
    result = response.json()
    print(f"Prediction: {result['result']['prediction']}")
    print(f"Confidence: {result['result']['confidence']:.2%}")

# All models prediction
with open('fundus_image.jpg', 'rb') as f:
    response = requests.post(
        'http://127.0.0.1:5000/predict/all',
        files={'file': f}
    )
    results = response.json()
    for model, result in results['results'].items():
        print(f"{model}: {result['prediction']} ({result['confidence']:.2%})")
```

## 🧪 Testing

Run the test suite to verify system functionality:

```bash
python test_unified_system.py
```

The test suite includes:
- Health check verification
- Individual model testing
- All models prediction testing
- Error handling validation

## 📁 Project Structure

```
medical-ai-system/
├── main_app.py              # Main Flask application
├── dr_app.py                # Standalone DR model server
├── glaucoma_app.py          # Standalone Glaucoma model server
├── retina_app.py            # Standalone Retinal model server
├── test_unified_system.py   # Comprehensive test suite
├── test_image_upload.py     # Image upload testing
├── requirements.txt         # Python dependencies
├── requirements_minimal.txt # Minimal dependencies
├── models/                  # AI model files
│   ├── dr_model.onnx
│   ├── glaucoma.pth
│   └── retina.pth
└── README.md               # This file
```

## 🔧 Configuration

### Model Configurations
The system uses standardized configurations for each model:

```python
MODEL_CONFIGS = {
    'dr': {
        'model_path': 'models/dr_model.onnx',
        'input_size': (456, 456),
        'labels': ['No DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']
    },
    'glaucoma': {
        'model_path': 'models/glaucoma.pth',
        'input_size': (224, 224),
        'labels': ['No Glaucoma', 'Glaucoma']
    },
    'retina': {
        'model_path': 'models/retina.pth',
        'input_size': (456, 456),
        'labels': ['BRVO', 'CRVO', 'Normal', 'RAO']
    }
}
```

### Environment Variables
- `FLASK_ENV`: Set to `development` for debugging
- `FLASK_PORT`: Default port is 5000

## 🐛 Troubleshooting

### Common Issues

1. **Models not loading**
   - Ensure model files are in the correct `models/` directory
   - Check file permissions and paths
   - Verify model file integrity

2. **CUDA/GPU errors**
   - Models automatically fall back to CPU if GPU is unavailable
   - For CPU-only inference, no additional configuration needed

3. **Image upload errors**
   - Supported formats: JPEG, PNG, BMP, TIFF
   - Minimum image size: 100×100 pixels
   - Maximum file size: Depends on server configuration

4. **Port conflicts**
   - Change the port in `main_app.py` if 5000 is occupied
   - Update API calls accordingly

### Performance Optimization
- Use GPU-enabled PyTorch for faster inference
- Implement image caching for repeated predictions
- Consider model quantization for deployment

## 📚 Medical Background

### Diabetic Retinopathy
A diabetes complication affecting the retina, classified into five stages from no DR to proliferative DR requiring immediate treatment.

### Glaucoma
A group of eye conditions damaging the optic nerve, often associated with increased intraocular pressure, leading to vision loss if untreated.

### Retinal Vascular Occlusion
Blockage of retinal blood vessels including:
- **BRVO**: Branch Retinal Vein Occlusion
- **CRVO**: Central Retinal Vein Occlusion
- **RAO**: Retinal Artery Occlusion

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Medical datasets and research communities
- PyTorch and ONNX development teams
- Flask web framework contributors
- Open-source medical AI research

## 📞 Support

For support, please open an issue in the GitHub repository or contact the development team.

---

**⚠️ Medical Disclaimer**: This system is for research and educational purposes only. Always consult qualified medical professionals for diagnosis and treatment decisions.

**🔬 EyeRa - Advancing Eye Care Through AI**
