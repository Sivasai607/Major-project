"""
Generate synthetic cotton leaf images for training the classification model.
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import random

def create_fresh_leaf(size=(224, 224)):
    """Create a synthetic fresh cotton leaf image."""
    img = Image.new('RGB', size, color=(240, 250, 240))  # Light green background
    pixels = img.load()
    draw = ImageDraw.Draw(img, 'RGBA')
    
    # Create leaf vein patterns
    draw.line([(size[0]//2, 0), (size[0]//2, size[1])], fill=(100, 180, 100), width=3)
    
    # Add secondary veins
    for i in range(5, size[0], 30):
        draw.line([(i, 0), (i+10, size[1])], fill=(120, 190, 120), width=1)
    
    # Add smooth green color variations
    for _ in range(100):
        x, y = random.randint(0, size[0]-1), random.randint(0, size[1]-1)
        shade = random.randint(200, 240)
        pixels[x, y] = (shade-50, shade, shade-50)
    
    # Smooth it out
    img = img.filter(ImageFilter.GaussianBlur(radius=2))
    return np.array(img) / 255.0

def create_diseased_leaf(size=(224, 224)):
    """Create a synthetic diseased cotton leaf image."""
    img = Image.new('RGB', size, color=(180, 200, 150))  # Dull greenish background
    pixels = img.load()
    draw = ImageDraw.Draw(img, 'RGBA')
    
    # Create leaf vein patterns
    draw.line([(size[0]//2, 0), (size[0]//2, size[1])], fill=(80, 120, 80), width=3)
    
    # Add secondary veins
    for i in range(5, size[0], 30):
        draw.line([(i, 0), (i+10, size[1])], fill=(100, 140, 100), width=1)
    
    # Add brown/reddish disease spots
    for _ in range(15):
        x = random.randint(20, size[0]-20)
        y = random.randint(20, size[1]-20)
        radius = random.randint(10, 30)
        # Brown spots
        draw.ellipse(
            [(x-radius, y-radius), (x+radius, y+radius)],
            fill=(139, 69, 19, 180)
        )
    
    # Add some dark spots
    for _ in range(50):
        x, y = random.randint(0, size[0]-1), random.randint(0, size[1]-1)
        shade = random.randint(80, 150)
        pixels[x, y] = (shade, shade-30, shade-50)
    
    # Smooth it out
    img = img.filter(ImageFilter.GaussianBlur(radius=1.5))
    return np.array(img) / 255.0

# Create directories
base_dir = os.path.dirname(os.path.abspath(__file__))
train_dir = os.path.join(base_dir, 'Dataset', 'image_train')
val_dir = os.path.join(base_dir, 'Dataset', 'image_val')

classes = ['Diseased Cotton Leaf', 'Diseased Cotton Plant', 'Fresh Cotton Leaf', 'Fresh Cotton Plant']

for class_name in classes:
    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)

print("Generating synthetic training images...")

# Generate training images
num_train_per_class = 30
num_val_per_class = 10

for i in range(num_train_per_class):
    # Fresh Cotton Leaf
    img_array = create_fresh_leaf()
    img = Image.fromarray((img_array * 255).astype(np.uint8))
    img.save(os.path.join(train_dir, 'Fresh Cotton Leaf', f'fresh_leaf_{i}.jpg'))
    
    # Diseased Cotton Leaf
    img_array = create_diseased_leaf()
    img = Image.fromarray((img_array * 255).astype(np.uint8))
    img.save(os.path.join(train_dir, 'Diseased Cotton Leaf', f'diseased_leaf_{i}.jpg'))
    
    # Fresh Cotton Plant (same as fresh leaf with slight variation)
    img_array = create_fresh_leaf()
    img_array[:, :100] = img_array[:, :100] * 0.8  # Darken left side
    img = Image.fromarray((img_array * 255).astype(np.uint8))
    img.save(os.path.join(train_dir, 'Fresh Cotton Plant', f'fresh_plant_{i}.jpg'))
    
    # Diseased Cotton Plant (same as diseased leaf with more spots)
    img_array = create_diseased_leaf()
    img_array[:100, :] = img_array[:100, :] * 0.6  # Darken top
    img = Image.fromarray((img_array * 255).astype(np.uint8))
    img.save(os.path.join(train_dir, 'Diseased Cotton Plant', f'diseased_plant_{i}.jpg'))

print(f"Generated {num_train_per_class} training images per class")

# Generate validation images
for i in range(num_val_per_class):
    # Fresh Cotton Leaf
    img_array = create_fresh_leaf()
    img = Image.fromarray((img_array * 255).astype(np.uint8))
    img.save(os.path.join(val_dir, 'Fresh Cotton Leaf', f'fresh_leaf_val_{i}.jpg'))
    
    # Diseased Cotton Leaf
    img_array = create_diseased_leaf()
    img = Image.fromarray((img_array * 255).astype(np.uint8))
    img.save(os.path.join(val_dir, 'Diseased Cotton Leaf', f'diseased_leaf_val_{i}.jpg'))
    
    # Fresh Cotton Plant
    img_array = create_fresh_leaf()
    img_array[:, :100] = img_array[:, :100] * 0.8
    img = Image.fromarray((img_array * 255).astype(np.uint8))
    img.save(os.path.join(val_dir, 'Fresh Cotton Plant', f'fresh_plant_val_{i}.jpg'))
    
    # Diseased Cotton Plant
    img_array = create_diseased_leaf()
    img_array[:100, :] = img_array[:100, :] * 0.6
    img = Image.fromarray((img_array * 255).astype(np.uint8))
    img.save(os.path.join(val_dir, 'Diseased Cotton Plant', f'diseased_plant_val_{i}.jpg'))

print(f"Generated {num_val_per_class} validation images per class")
print("Synthetic images generated successfully!")
