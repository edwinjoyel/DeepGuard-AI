import streamlit as st
import os
import subprocess
import shutil
from PIL import Image

st.set_page_config(page_title="Deepfake Video Detection System", page_icon="🕵️‍♂️")

st.title("DeepGuard AI")
st.write("Upload a video to analyze it for AI manipulation.")

uploaded_file = st.file_uploader("Choose an MP4 video", type=["mp4"])

if uploaded_file is not None:
    st.video(uploaded_file)
    
    if st.button("Analyze Video"):
        with st.spinner("Processing video and extracting faces... this might take a minute."):
            
            # --- BULLETPROOF ABSOLUTE PATHS ---
            BASE_DIR = os.path.abspath(os.path.join(os.getcwd(), ".."))
            TEMP_DIR = os.path.join(BASE_DIR, "temp_upload")
            DATASET_DIR = os.path.join(BASE_DIR, "my_dataset", "test_set", "DFDC")
            PREPROCESSING_DIR = os.path.join(BASE_DIR, "preprocessing")
            VIT_DIR = os.path.join(BASE_DIR, "cross-efficient-vit")
            
            # --- AGGRESSIVE CLEANUP ---
            if os.path.exists(TEMP_DIR):
                shutil.rmtree(TEMP_DIR)
            os.makedirs(TEMP_DIR, exist_ok=True)
            
            if os.path.exists(DATASET_DIR):
                shutil.rmtree(DATASET_DIR)
            os.makedirs(DATASET_DIR, exist_ok=True)
            
            # --- SAVE VIDEO ---
            video_path = os.path.join(TEMP_DIR, "test_subject.mp4")
            with open(video_path, "wb") as f:
                f.write(uploaded_file.read())  
            
            # --- 1. RUN DETECTION ---
            subprocess.run(
                ["python", "detect_faces.py", "--data_path", TEMP_DIR, "--dataset", "DFDC"],
                cwd=PREPROCESSING_DIR
            )
            
            # --- 2. RUN EXTRACTION ---
            subprocess.run(
                ["python", "extract_crops.py", "--data_path", TEMP_DIR, "--output_path", DATASET_DIR, "--dataset", "DFDC"],
                cwd=PREPROCESSING_DIR
            )
            
            # --- SANITY CHECK & FACE VIEWER ---
            extracted_folder = os.path.join(DATASET_DIR, "test_subject")
            if os.path.exists(extracted_folder) and len(os.listdir(extracted_folder)) > 0:
                face_files = os.listdir(extracted_folder)
                num_faces = len(face_files)
                st.info(f"✅ Successfully extracted {num_faces} face frames!")
                
                # NEW: Display the first 5 faces so you can see what the AI sees!
                st.write("### What the AI is analyzing:")
                cols = st.columns(min(5, num_faces))
                for i in range(min(5, num_faces)):
                    img_path = os.path.join(extracted_folder, face_files[i])
                    # Try to open and display the image safely
                    try:
                        img = Image.open(img_path)
                        cols[i].image(img, use_container_width=True)
                    except Exception as e:
                        cols[i].write("Image error")
                        
                st.write("Running AI analysis...")
            else:
                st.error("❌ Failed to extract faces. The AI couldn't find a clear face in this video.")
                st.stop() 
            
            # --- 3. RUN MODEL ---
            subprocess.run(
                ["python", "test.py", "--model_path", "pretrained_models/cross_efficient_vit.pth", "--config", "configs/architecture.yaml", "--dataset", "DFDC", "--batch_size", "16"],
                cwd=VIT_DIR
            )
            
            # --- 4. READ RESULTS ---
            results_file = os.path.join(VIT_DIR, "DFDC_cross_efficient_vit.pth_labels.txt")
            
            if os.path.exists(results_file):
                with open(results_file, "r") as f:
                    lines = f.readlines()
                    
                if len(lines) > 0:
                    last_line = lines[-1]
                    try:
                        score_str = last_line.split("-->")[1].split("(CORRECT")[0].strip()
                        score = float(score_str)
                        
                        st.subheader("Analysis Complete!")
                        
                        if score == 0.5:
                            st.warning("⚠️ The model couldn't properly read the face images (Neutral 50% score given).")
                        elif score > 0.5:
                            st.error(f"🚨 ALERT: This video is likely a DEEPFAKE. (Confidence: {score*100:.1f}%)")
                        else:
                            st.success(f"✅ CLEAR: This video appears to be REAL. (Fake Probability: {score*100:.1f}%)")
                            
                        st.progress(score)
                        
                    except:
                        st.warning("Could not parse the exact score.")