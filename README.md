# AFONO

**Multimodal AI for Sign-Language Communication**

AFONO is an ongoing project exploring how computer vision and machine learning can support communication between sign-language users and people who do not understand sign language.

The current work focuses on extracting structured visual information from sign-language videos as a foundation for future recognition and translation experiments.

## Current Progress

- Processing sign-language video samples.
- Using MediaPipe Holistic to extract body, hand and facial landmarks.
- Saving extracted landmark sequences as NumPy `.npy` files for each video.
- Organising extracted data for subsequent machine-learning experiments.

Each processed video is represented as a sequence of landmark frames, using MediaPipe's normalised x, y and z coordinates.

## Planned Development

- Continuous sign-language phrase recognition.
- Sentence-level text generation from recognised signs.
- Handling incomplete or ambiguous gestures.
- Confidence-aware predictions and alternative suggestions.
- Exploring visual and pose-based information together.

These are planned features and are not yet completed.

## Technology Stack

- Python
- MediaPipe Holistic
- OpenCV
- NumPy
- Computer Vision
- Machine Learning

## Project Status

**Currently in development.**

The present focus is video processing and landmark extraction. Recognition and translation components are part of the planned development.

## Author

**Monish Giridhar**  
MCA Student, PES University

- GitHub: https://github.com/monishgiridhar
- LinkedIn: (https://www.linkedin.com/in/monish-giridhar)
