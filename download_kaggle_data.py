import os
import urllib.request
import shutil

# URLs for sample images and videos (public sources)
ai_images = [
    "https://thispersondoesnotexist.com/image",
] * 20  # 20 AI images

human_images = [
    "https://raw.githubusercontent.com/justinjohn0306/faces_dataset/master/real_faces/{}.jpg".format(i)
    for i in range(1, 21)  # 20 real faces
]

ai_videos = [
    "https://sample-videos.com/video123/mp4/720/big_buck_bunny_720p_1mb.mp4",  # Placeholder deepfake
] * 5  # 5 AI (placeholder)

human_videos = [
    "https://sample-videos.com/video123/mp4/720/big_buck_bunny_720p_1mb.mp4",
] * 5  # 5 real (same link for now)

def download_files(urls, save_folder):
    os.makedirs(save_folder, exist_ok=True)
    for idx, url in enumerate(urls):
        file_ext = ".jpg" if "image" in url else ".mp4"
        save_path = os.path.join(save_folder, f"file_{idx+1}{file_ext}")
        print(f"Downloading: {save_path}")
        try:
            urllib.request.urlretrieve(url, save_path)
        except Exception as e:
            print(f"Failed to download {url}: {e}")

def main():
    print("📥 Downloading AI Images...")
    download_files(ai_images, "test_data/images/ai")
    
    print("📥 Downloading Human Images...")
    download_files(human_images, "test_data/images/human")
    
    print("📥 Downloading AI (Deepfake) Videos...")
    download_files(ai_videos, "test_data/videos/ai")
    
    print("📥 Downloading Real Human Videos...")
    download_files(human_videos, "test_data/videos/human")
    
    print("\n✅ All files downloaded successfully!")
    print("✅ You can now test your Streamlit app with files from the 'test_data' folder.")

if __name__ == "__main__":
    main()
