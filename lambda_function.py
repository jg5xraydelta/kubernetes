import json
import onnxruntime as ort
import numpy as np
from PIL import Image

def lambda_handler(event, context):
    try:
        session = ort.InferenceSession('/var/task/hair_classifier_empty.onnx')
        input_name = session.get_inputs()[0].name
        input_shape = session.get_inputs()[0].shape
        
        if len(input_shape) == 4:
            img_size = (input_shape[2], input_shape[3])
        else:
            img_size = (200, 200)
        
        img = Image.open('/var/task/hwk_image.jpeg').convert('RGB')
        img = img.resize(img_size)
        
        # Convert to numpy and normalize - EXPLICITLY USE FLOAT32
        img_array = np.array(img).astype(np.float32) / 255.0
        
        # Apply ImageNet normalization - KEEP AS FLOAT32
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        img_array = (img_array - mean) / std
        
        # Transpose to NCHW
        img_array = img_array.transpose(2, 0, 1)
        img_array = np.expand_dims(img_array, axis=0).astype(np.float32)  # ENSURE FLOAT32
        
        print(f"Input dtype: {img_array.dtype}")
        print(f"Input shape: {img_array.shape}")
        
        # Run inference
        outputs = session.run(None, {input_name: img_array})
        output = outputs[0]
        
        predicted_class = int(np.argmax(output, axis=1)[0])
        
        print(f"Predicted class: {predicted_class}")
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                'predicted_class': predicted_class,
                'raw_output': output.tolist()
            })
        }
        
    except Exception as e:
        import traceback
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': str(e),
                'stack_trace': traceback.format_exc()
            })
        }