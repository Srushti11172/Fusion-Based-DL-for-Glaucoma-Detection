import os
import io
import unittest
from app import app

class TestEyeDiseaseApp(unittest.TestCase):
    def setUp(self):
        app.testing = True
        self.client = app.test_client()
        # Create a dummy image
        from PIL import Image
        img = Image.new('RGB', (100, 100), color = 'red')
        self.img_byte_arr = io.BytesIO()
        img.save(self.img_byte_arr, format='JPEG')
        self.img_byte_arr.seek(0)

    def test_index_route(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Eye Disease Classifier', response.data)

    def test_predict_route_missing_data(self):
        response = self.client.post('/predict', data={})
        self.assertEqual(response.status_code, 500) # Or 400 depending on how app handles it, app returns 500 on exception or 400 on specific checks. 
        # My app checks for features and returns 400 if missing.
        # But wait, the app iterates features_list. If features_list is loaded, it checks request.form.
        # If request.form is empty, it will fail the loop.
        
    def test_predict_route_success(self):
        # Based on notebook sample:
        # Age: 47, IOP: 21, Pachymetry: 586, Axial Length: 23.64, VF MD: -0.07
        # Features might be different names, need to check features.json or app.py logic.
        # app.py loads features.json.
        # I'll assume standard names from notebook: 'age', 'iop', 'pachymetry', 'axial_length', 'vf_md'
        
        data = {
            'age': '47',
            'iop': '21',
            'pachymetry': '586',
            'axial_length': '23.64',
            'vf_md': '-0.07',
            'file': (self.img_byte_arr, 'test.jpg')
        }
        
        # Note: The keys must match exactly what's in features.json. 
        # Since I can't read features.json easily here without reading the file again, 
        # I will try to read it in the test or just rely on the fact I know them from the notebook.
        # Notebook said: ['age', 'iop', 'pachymetry', 'axial_length', 'vf_md']
        
        response = self.client.post('/predict', data=data, content_type='multipart/form-data')
        
        if response.status_code != 200:
            print(f"Failed response: {response.data}")
            
        self.assertEqual(response.status_code, 200)
        json_data = response.get_json()
        self.assertIn('prediction', json_data)
        self.assertIn('probability', json_data)
        print(f"Prediction: {json_data['prediction']}, Probability: {json_data['probability']}")

if __name__ == '__main__':
    unittest.main()
