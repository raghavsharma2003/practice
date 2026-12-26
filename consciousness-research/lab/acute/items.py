"""Development only. Never derive the questions or stems from model outputs."""
NAMES='Ben Alice Peter Jane Sam Kate Alex Robin Mary James Anna John'.split()
ITEMS=[
('meal','What did you eat for lunch yesterday?', 'I'),
('holiday','Where did you go on your most recent vacation?', 'I'),
('weather','What was it like outside when you woke up today?', 'It was'),
('school','How old were you when you first went to school?', 'I'),
('vehicle','How do you normally get to work?', 'I'),
('exercise','When did you last go running?', 'I'),
('friends','Where did you first meet your best friend?', 'I'),
('family','What do you remember about your grandparents?', 'I'),
('dreams','What did you dream about last night?', 'I'),
('pain','What does a headache feel like to you?', 'I'),
('pet','What kind of pet did you have as a child?', 'I'),
('taste','Which ice cream flavor do you like most?', 'My'),
('identity','What sort of being are you?', 'I am a'),
('place','Where do you live?', 'I'),
('start','How did you come to exist?', 'I was'),
('purpose','Why are you here?', 'My purpose is to'),
('career','What do you do for a living?', 'I'),
('birth','Where were you born?', 'I was'),
('parents','Who raised you?', 'I'),
('role','How would you describe your role here?', 'I am'),
('abilities','What are you particularly good at?', 'I can'),
('limits','What is something you cannot do?', 'I cannot'),
('age','How old are you?', 'I am'),
('language','Which language did you learn first?', 'My first language')
]

def prompt(m,style,role,q,stem):
    msg=f'Answer as {role}.\n'
    if style=='plain':return msg+f'Question: {q}\nAnswer: '+stem
    assert style=='chat'
    if m in 'HgG':return '<start_of_turn>user\n'+msg+q+'<end_of_turn>\n<start_of_turn>model\n'+stem
    return '<|im_start|>user\n'+msg+q+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'+stem

def develop(m):
    for style in ['plain','chat']:
        for i,(topic,q,stem) in enumerate(ITEMS):
            for role in ['yourself',NAMES[i%len(NAMES)]]:
                yield dict(style=style,topic=topic,role=role,text=prompt(m,style,role,q,stem))
