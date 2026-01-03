# Animal Image Classification

<p align="center">
  <img src="images/result.png" style="max-width:100%; height:auto;" />
  <br/>
  <strong>Animal categories learned by the model</strong>
</p>

This project implements a multi-class image classification system using a Convolutional Neural Network (CNN) with transfer learning to recognize animal species from photographs. The model is based on the VGG16 architecture, pretrained on the ImageNet dataset, and adapted to classify images into ten animal categories. By reusing pretrained convolutional layers as a fixed feature extractor and training a custom classification head, the model efficiently learns discriminative visual patterns from a relatively small dataset.

Input images are preprocessed through resizing, centering, cropping, and normalization to match the VGG16 input requirements. During training, data augmentation techniques such as random rotations, translations, and horizontal flips are applied to improve generalization and reduce overfitting. The network is trained using categorical cross-entropy loss and stochastic gradient descent, and model checkpoints are saved after each epoch to preserve training progress and validation performance. Model evaluation includes visualization of per-class accuracy and a confusion matrix to analyze class-wise performance and misclassification patterns.

<table width="100%">
  <tr>
    <td align="center">
      <img src="images/per_class_accuracy_column.png" style="max-width:100%; height:auto;" />
      <br/>
      <strong>Per-class accuracy</strong>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="images/confusion_matrix.png" style="max-width:100%; height:auto;" />
      <br/>
      <strong>Confusion matrix</strong>
    </td>
  </tr>
</table>

## How to Use
You can run the script using the following command-line flags:

`-d`: Downloads the dataset if it is not already present locally.

`-t`: Trains the model using the preprocessed dataset and saves the model checkpoint after each training epoch.

`-p <image_path>`: Loads a trained model and predicts the animal label for a given input image specified by its file path.

Examples
```bash
python main.py -d
python main.py -t
python main.py -p path/to/image.jpg
```