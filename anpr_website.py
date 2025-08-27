from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import pytesseract
import re
import os
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# tentukan path ke tesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Fungsi-fungsi ANPR dari kode asli
def preprocess_image(image):
    """Mempersiapkan gambar untuk proses deteksi plat"""
    # Konversi ke RGB
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Konversi ke grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Reduksi noise dengan bilateral filter (lebih baik menjaga edges)
    blurred = cv2.bilateralFilter(gray, 11, 17, 17)
    
    # Deteksi tepi dengan Canny
    edged = cv2.Canny(blurred, 30, 200)
    
    return img, gray, blurred, edged

def find_license_plate_contours(edged_img, original_img):
    """Mencari kontur yang kemungkinan adalah plat nomor"""
    # Temukan kontur
    contours, _ = cv2.findContours(edged_img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]  # Ambil 10 kontur terbesar
    
    plate_contour = None
    for contour in contours:
        # Approximasi kontur
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.018 * perimeter, True)
        
        # Jika kontur memiliki 4 sudut, kemungkinan adalah plat nomor
        if len(approx) == 4:
            plate_contour = approx
            # Dapatkan coordinates dan pastikan ukurannya wajar untuk plat nomor
            x, y, w, h = cv2.boundingRect(plate_contour)
            aspect_ratio = w / h
            if 2 <= aspect_ratio <= 5:  # Rasio aspek typical untuk plat nomor
                break
            else:
                plate_contour = None
    
    # Jika ditemukan kontur plat
    if plate_contour is not None:
        # Buat mask untuk plat
        mask = np.zeros(edged_img.shape, np.uint8)
        cv2.drawContours(mask, [plate_contour], 0, 255, -1)
        
        # Ekstrak plat
        x, y, w, h = cv2.boundingRect(plate_contour)
        plate_img = original_img[y:y+h, x:x+w]
        
        return plate_img, (x, y, w, h)
    else:
        # Jika tidak ditemukan kontur persegi, coba gunakan metode alternatif
        return find_license_plate_alternative(edged_img, original_img)

def find_license_plate_alternative(edged_img, original_img):
    """Metode alternatif untuk menemukan plat nomor"""
    # Cari kontur lagi dengan parameter berbeda
    contours, _ = cv2.findContours(edged_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    # Urutkan kontur berdasarkan area
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h
        
        # Filter berdasarkan rasio aspek dan ukuran
        if 2 <= aspect_ratio <= 5 and w > 100 and h > 30:
            plate_img = original_img[y:y+h, x:x+w]
            return plate_img, (x, y, w, h)
    
    return None, None

def enhance_plate_image(plate_img):
    """Meningkatkan kualitas gambar plat untuk OCR yang lebih baik"""
    # Konversi ke grayscale
    gray_plate = cv2.cvtColor(plate_img, cv2.COLOR_RGB2GRAY)
    
    # Gunakan adaptive threshold untuk menangani variasi pencahayaan
    thresh = cv2.adaptiveThreshold(gray_plate, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                  cv2.THRESH_BINARY, 11, 2)
    
    # Morphological operations untuk membersihkan noise
    kernel = np.ones((1, 1), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    return thresh

def recognize_plate_text(plate_img):
    """Mengenali teks pada plat nomor"""
    # Tingkatkan kualitas gambar plat
    enhanced_plate = enhance_plate_image(plate_img)
    
    # Gunakan Tesseract untuk OCR
    custom_config = r'--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    text = pytesseract.image_to_string(enhanced_plate, config=custom_config)
    
    # Bersihkan dan format teks
    cleaned_text = clean_plate_text(text)
    
    return cleaned_text

def clean_plate_text(text):
    """Membersihkan dan memformat teks plat nomor"""
    # Hapus karakter khusus dan spasi berlebihan
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Format sesuai pola plat nomor Indonesia (biasanya 1-4 digit, lalu 1-3 huruf)
    parts = text.split()
    if len(parts) >= 2:
        # Gabungkan semua digit pertama sebagai angka
        numbers = ''.join([c for c in parts[0] if c.isdigit()])
        letters = ''.join([c for c in ' '.join(parts[1:]) if c.isalpha()])
        
        # Batasi panjang angka dan huruf
        numbers = numbers[:4]  # Maksimal 4 digit
        letters = letters[:3]  # Maksimal 3 huruf
        
        return f"{numbers} {letters}"
    
    return text

def process_image(image_path):
    """Fungsi utama untuk menjalankan ANPR"""
    # Baca gambar
    img = cv2.imread(image_path)
    if img is None:
        return None, None, None, None, None, None
    
    # Preprocessing gambar
    original, gray, blurred, edged = preprocess_image(img)
    
    # Temukan plat nomor
    plate_img, plate_coords = find_license_plate_contours(edged, original)
    
    plate_text = None
    if plate_img is not None:
        # Kenali teks pada plat
        plate_text = recognize_plate_text(plate_img)
        
        # Gambar bounding box pada plat
        x, y, w, h = plate_coords
        cv2.rectangle(original, (x, y), (x+w, y+h), (0, 255, 0), 3)
    
    # Simpan gambar hasil untuk ditampilkan di web
    result_images = []
    for idx, (image, title) in enumerate([
        (original, 'Gambar Asli'),
        (gray, 'Grayscale'),
        (blurred, 'Blurred'),
        (edged, 'Edges'),
        (plate_img, 'Plat Terdeteksi') if plate_img is not None else (None, None)
    ]):
        if image is not None:
            # Konversi gambar ke format base64 untuk ditampilkan di HTML
            _, buffer = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if len(image.shape) == 3 else image)
            img_str = base64.b64encode(buffer).decode('utf-8')
            result_images.append((img_str, title))
    
    return plate_text, result_images

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process():
    if 'image' not in request.files:
        return jsonify({'error': 'Tidak ada file yang diunggah'})
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Tidak ada file yang dipilih'})
    
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Proses gambar
        plate_text, result_images = process_image(filepath)
        
        # Hapus file setelah diproses
        os.remove(filepath)
        
        if plate_text is None:
            return jsonify({'error': 'Gagal memproses gambar atau plat tidak terdeteksi'})
        
        return jsonify({
            'plate_text': plate_text,
            'images': result_images
        })

if __name__ == '__main__':
    # Buat folder uploads jika belum ada
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])
    
    app.run(debug=True)