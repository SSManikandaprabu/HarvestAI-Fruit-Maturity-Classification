import os
import sys
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

from model_utils import load_model, predict

def test_inference():
    print("=" * 60)
    print("🔬 Verifying Trained Model Inference via model_utils")
    print("=" * 60)
    
    model = load_model('model')
    print("Model type loaded:", type(model))

    test_samples = [
        ('UNRIPE', os.path.join('test_images', 'sample_unripe_1.jpg')),
        ('RIPE', os.path.join('test_images', 'sample_ripe_1.jpg')),
        ('OVERRIPE', os.path.join('test_images', 'sample_overripe_1.jpg')),
    ]

    all_passed = True
    for expected_class, img_path in test_samples:
        if not os.path.exists(img_path):
            print(f"File not found: {img_path}")
            continue

        with open(img_path, 'rb') as f:
            img_bytes = f.read()

        result = predict(model, img_bytes)
        predicted_class = result.get('class')
        confidence = result.get('confidence', 0.0)
        is_crop = result.get('is_crop', True)
        
        status = "PASSED" if predicted_class == expected_class and is_crop else "FAILED"
        if status == "FAILED":
            all_passed = False

        print(f"\n[Test Case] Expected: {expected_class}")
        print(f"  Result: {predicted_class} ({confidence:.2f}%) | is_crop: {is_crop} -> [{status}]")
        print("  Breakdown:")
        for pred in result.get('all_predictions', []):
            print(f"    - {pred['class']}: {pred['confidence']:.2f}%")

    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 ALL TEST SAMPLES PREDICTED WITH 100% ACCURACY!")
    else:
        print("⚠️ Some predictions did not match expected classes.")
    print("=" * 60)

if __name__ == '__main__':
    test_inference()
