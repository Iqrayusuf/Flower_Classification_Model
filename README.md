# Flower Classification

A convolutional neural network that recognises daisies, dandelions, roses, sunflowers and tulips from a photo, with a Streamlit app for trying your own images.

**Built with:** Python, TensorFlow/Keras, Streamlit, Matplotlib

## Approach

- 4,317 images in five classes, split 80/20 into training and validation.
- Random flips, rotation and zoom to reduce overfitting.
- Three convolution and pooling blocks, dropout, then a dense layer (about 4 million parameters), trained from scratch for 15 epochs.

## Results

| | Accuracy |
|---|---|
| Training | 76.8% |
| Validation | **72.1%** |

Guessing at random would score about 20%. Validation accuracy was still rising slowly when training stopped, and the next step would be transfer learning with a pretrained network such as MobileNetV2.

## Run it

```bash
git clone https://github.com/Iqrayusuf/Flower_Classification_Model.git
cd Flower_Classification_Model
pip install tensorflow streamlit matplotlib
streamlit run app.py
```

Try it with the photos in `Samples/`. The repo includes the image dataset, so cloning takes a while (about 290 MB).

## Structure

```
Images/                   dataset, one folder per flower
Samples/                  test photos
Flower_Recognition.ipynb  training
Flower_Recog_Model.h5     trained model
app.py                    Streamlit app
```
