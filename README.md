# Eyes by Hefestru Fund
At Hefestru Fund we seek to help people using technology. 

# Uses
The purpose of the Eyes project is to help blind people better understand the world around them. Something as simple as knowing that the door is 5 meters to the right, without having to ask, will help them be more independent.

# Model
The goal for the next few months is to train our own model. Meanwhile, we use the Open Images Dataset V7 (https://storage.googleapis.com/openimages/web/index.html) which has more than 600 classes and among them are those necessary for a blind person (stairs, people, vehicles, traffic lights, doors, chairs).

# Virtual environment commands (create, activate, install dependencies, run, deactivate)
python3 -m venv venv 
source venv/bin/activate
pip install -r requirements.txt
python detector.py
deactivate

# Hardware
Luxonis OAK-D Pro Camera. 

# TO-DO
- [ ] TTS
- [ ] OCR
- [ ] Face recognition
- [ ] Road/sidewalk detector