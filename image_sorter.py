import os
import shutil
import cv2

def create_directories(base_path, categories):
    for category in categories:
        os.makedirs(os.path.join(base_path, category), exist_ok=True)

def move_image(image_path, category, base_path):
    dest_path = os.path.join(base_path, category, os.path.basename(image_path))
    shutil.move(image_path, dest_path)

def label_images(image_folder, base_path):
    categories = {
        '1': 'head_echo',
        '2': 'specular_trail_echo',
        '3': 'head_echo_with_flare',
        '4': 'unknown',
        '5': 'multiple_head_echoes',
        '6': 'head_echo_with_nonspecular_trail_echo',
        '7': 'blip'        
    }
    
    create_directories(base_path, categories.values())
    import glob
    images=glob.glob("/data1/maarsy_images/2*/*/2*cnn.png")
    #print(images)
    #images = [f for f in os.listdir(image_folder) if f.lower().endswith(('png', 'jpg', 'jpeg'))]
    
    for image in images:
        image_path = os.path.join(image_folder, image)
        img = cv2.imread(image_path)
        # Scale factor (increase by 2x)
        scale = 4.0  
        width = int(img.shape[1] * scale)
        height = int(img.shape[0] * scale)
        resized = cv2.resize(img, (width, height))
        cv2.imshow("Label Image", resized)
        print(f"Label the image {image} by pressing 1-6 on your keyboard")
        
        while True:
            print(f"Label the image {image} by pressing 1-6 on your keyboard")
            for cat in categories.keys():
                print("%s %s"%(cat,categories[cat]))
            key = cv2.waitKey(0) & 0xFF
            if chr(key) in categories:
                move_image(image_path, categories[chr(key)], base_path)
                print(f"Moved {image} to {categories[chr(key)]}")
                break
        
        cv2.destroyAllWindows()

if __name__ == "__main__":
    image_folder = "/data1/maarsy_images"  # Folder containing images to label
    base_path = "/data1/sorted_images"  # Folder to store sorted images
    label_images(image_folder, base_path)
