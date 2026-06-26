# Garbage Sorter
My project is about classifying trash into one of two categories. Either recyclable or non-recyclable. My AI uses a large range of photos from Kaggle and tries to find similarities between the input and said data. The next steps of this project for me is to add more than two categories like perhaps electronic waste.

Although this project works pretty well, it was pretty rushed and if I had more time there are a few things that I would change. Firstly, while testing my dataset, I found that there was a problem. My two datasets aren't recyclable and non-recyclable but instead, recyclable and garbage. This might not seem like a big difference but some things, like a computer are neither trash or recycling but e-waste. This causes some problems since the AI gets confused and instead classifies it as something recyclable. Secondly, my AI also sometimes classifies things falsely like when I put a banana in front of it, it looks at something on the table and classifies it as recyclable.

We developed a CNN using tensorflow/keras to classify camera images into recyclable and non-recycalable categories. The model was trained using the Adam optimizer with binary cross-entropy loss and uses convolution, max pooling, and fully connected layers to learn visual features from the dataset.

# Running this project
1. Go to the Jetson Terminal
2. Enter the command, source venv/bin/activate, to activate the environment
3. Run the AI using the command, python main.py
4. Point your camera around at recyclable or non-recyclable things to get an output.

link to dataset: (https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2/data)

Examples are in the Folder

# Folder Structure
Recyclable AI 
-> Dataset
	->non-recyclable
	->recyclable
-> Model
	->recycle_model.keras
-> venv (environment)
-> main.py
-> README.md
-> Requirements.txt
-> train.py
-> Recyclable Example.png
-> Non-Recycable Example.png

# Necessary materials
1. Jetson Orin (Nano)
2. Webcam
3. Computer/Laptop
4. Dummy plug/monitor

# Libraries that I used
1. tensorflow: Helps make it easier to process data and train your AI by automating the complex mathematical and engineering work behind machine learning.
2. tensorflow.keras: Helps the user use TensorFlow more easily and helps shorten the code.
	The previous two libraries were used in train.py to:
	Manage the data while also optimizing images
	Set up neural network processing layers.
	Run the learning cycles and saves the final model file.
	In main.py it:
	Loads the saved AI model and uses it to identify items in the video.
3. os: Helps the user manage files, folders, and system paths without writing custom system terminal commands.
	The previous library is used in train.py to:
	Create a new directory named "model"
4. cv2: Helps the user load, edit, and prepare visual data so that AI models can understand it.
	This library is only used in main.py and is used to:
	Open the webcam and capture live video frames.
	Resizes the images, overlay the text results, and show the live video window.
5. numpy: Helps the user manage, store, and process massive arrays of numbers.
	This library is only used in main.py to:
	Format the video frames so the AI can read them.

# Video (https://drive.google.com/drive/folders/1drBxUXVKHXkVo2Cg6OADxOyaoWNQT1fc?dmr=1&ec=wgc-drive-%5Bmodule%5D-goto) or (https://youtu.be/GCTBB1kL-kE)
