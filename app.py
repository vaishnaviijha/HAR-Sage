from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import streamlit.components.v1 as components
from live_features import extract_window_features
from sklearn.metrics import ConfusionMatrixDisplay

ROOT=Path(__file__).resolve().parent
MODEL_PATH=ROOT/'models'/'har_random_forest.joblib'
EVAL_PATH=ROOT/'models'/'evaluation.json'
COMPARE_PATH=ROOT/'models'/'model_comparison.csv'
LIVE_MODEL_PATH=ROOT/'models'/'har_live_model.joblib'
MOTIONSENSE_MODEL_PATH=ROOT/'models'/'har_motionsense_model.joblib'
TEST_X=ROOT/'data'/'test_features.csv'
TEST_Y=ROOT/'data'/'test_labels.csv'
ACTIVITIES=['WALKING','WALKING_UPSTAIRS','WALKING_DOWNSTAIRS','SITTING','STANDING','LAYING']

st.set_page_config(page_title='HAR-Sage | Activity Intelligence',page_icon='🧭',layout='wide')
LIVE_COMPONENT=components.declare_component('har_sage_live_sensor', path=str(ROOT/'live_sensor_component'))
st.markdown('''<style>
.block-container{max-width:1200px;padding-top:1.4rem;padding-bottom:3rem}
.hero{padding:25px 28px;border-radius:18px;background:linear-gradient(120deg,#101a35,#173b59 58%,#087e83);color:white;margin-bottom:18px}
.hero h1{color:white;margin:0;font-size:2.15rem}.hero p{color:#d9e9f4;margin:6px 0 0}
.smallmuted{color:#8291a5;font-size:.9rem}.metric-card{padding:14px;border:1px solid rgba(128,128,128,.25);border-radius:13px}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🧭 HAR-Sage</h1><p>Human Activity Recognition · Machine Learning Analysis Platform</p><p>Explore data, compare classifiers and predict activity from UCI-HAR feature samples.</p></div>',unsafe_allow_html=True)

@st.cache_resource
def load_bundle(): return joblib.load(MODEL_PATH)

def ready():
    if not MODEL_PATH.exists():
        st.warning('The trained model has not been created yet. First run: python train.py')
        st.code('python -m pip install -r requirements.txt\npython train.py\nstreamlit run app.py',language='powershell')
        st.info('Training downloads the public UCI-HAR dataset and creates the model and evaluation files.')
        return False
    return True

pages=st.tabs(['🏠 Overview','🔮 Predict Activity','📱 Live Sensor Mode','⚖️ Compare Models','📊 Evaluation','🗂️ Dataset Explorer','🧠 ML Explainer','🚨 Alert Prototype'])
with pages[0]:
    st.subheader('Project overview')
    st.write('HAR-Sage is a supervised multi-class classification project. It predicts one of six activities from 561 pre-computed features in the UCI Human Activity Recognition Using Smartphones dataset.')
    cols=st.columns(4)
    for c,(v,l) in zip(cols,[('6','Activity classes'),('561','Input features'),('30','Participants'),('50 Hz','Original sampling rate')]):
        with c: st.metric(l,v)
    st.markdown('#### System workflow')
    st.code('UCI-HAR dataset → preprocessing → classifier training → subject-wise cross-validation → test evaluation → mobile-friendly prediction interface')
    st.info('Dataset Mode uses pre-computed UCI-HAR features. Live Sensor Mode can request readings from a compatible phone browser; it is an experimental, separately trained model.')
    st.markdown('#### Recognized activities')
    st.write(' · '.join(ACTIVITIES))
    if MODEL_PATH.exists():
        b=load_bundle(); m=b['metrics']; st.success('Trained Random Forest model is ready.')
        c=st.columns(3); c[0].metric('Test accuracy',f"{m['test_accuracy']:.2%}"); c[1].metric('Test macro F1',f"{m['test_f1_macro']:.2%}"); c[2].metric('Features',m['n_features'])

with pages[1]:
    st.subheader('Predict an activity')
    if ready():
        bundle=load_bundle(); model=bundle['model']; names=bundle['feature_names']
        st.caption('Choose a held-out test example or upload a CSV with exactly 561 feature columns.')
        mode=st.radio('Input method',['Use a test sample','Upload feature CSV'],horizontal=True)
        row=None; actual=None
        if mode=='Use a test sample':
            if TEST_X.exists() and TEST_Y.exists():
                X=pd.read_csv(TEST_X, header=0)
                y=pd.read_csv(TEST_Y)
                idx=st.number_input('Test sample number',min_value=0,max_value=len(X)-1,value=0,step=1)
                # Use NumPy arrays for model input: UCI-HAR has repeated feature names.
                # The model needs the 561 values in their original order, not unique headers.
                row=X.iloc[[int(idx)]].to_numpy(dtype=np.float32)
                actual=y.iloc[int(idx)]['actual_activity']
                st.caption('The true label is hidden until after prediction to keep the demonstration honest.')
            else: st.error('Test samples not found. Run python train.py again.')
        else:
            up=st.file_uploader('Upload CSV',type=['csv'])
            if up:
                data=pd.read_csv(up)
                if data.shape[1]!=len(names):
                    st.error(f'Expected {len(names)} feature columns; received {data.shape[1]}.')
                elif data.isna().any().any():
                    st.error('CSV contains missing values. Clean the file before prediction.')
                else:
                    # Preserve the uploaded column order and values; avoid duplicate-name DataFrames.
                    row=data.iloc[[0]].to_numpy(dtype=np.float32)
                    st.caption(f'Using the first row of {len(data)} uploaded rows.')
        if row is not None:
            if st.button('Predict Activity',type='primary',use_container_width=True):
                pred=int(model.predict(row)[0]); label=bundle['activity_names'][pred]
                st.success(f'Predicted activity: {label.replace("_"," ")}')
                if hasattr(model,'predict_proba'):
                    probs=model.predict_proba(row)[0]
                    pcols=st.columns(3)
                    for j,(lab,p) in enumerate(zip(model.classes_,probs)):
                        pcols[j%3].metric(bundle['activity_names'][int(lab)].replace('_',' ').title(),f'{p:.1%}')
                if actual is not None:
                    if label==actual: st.success(f'Correct prediction. Actual activity: {actual.replace("_"," ")}')
                    else: st.warning(f'Actual activity: {actual.replace("_"," ")}. The model prediction differs.')

with pages[2]:
    st.subheader('Live phone-sensor recognition')
    st.write('Capture one short motion window using your phone’s built-in accelerometer and gyroscope. No Arduino, ESP32 or external wearable is required.')

    live_choice = st.radio(
        'Choose the live recognition model',
        ['UCI-HAR · 6 activities', 'MotionSense · 5 activities'],
        horizontal=True
    )

    use_motionsense = live_choice.startswith('MotionSense')
    selected_path = MOTIONSENSE_MODEL_PATH if use_motionsense else LIVE_MODEL_PATH

    if use_motionsense:
        st.warning(
            'MotionSense supports five activities: walking, walking upstairs, '
            'walking downstairs, sitting and standing. It does not contain a '
            'LAYING class. Its recordings used an iPhone carried in a front '
            'pocket, so hand-held phone predictions may still be inaccurate.'
        )
    else:
        st.warning(
            'Experimental mode: UCI-HAR was recorded using a phone worn at the '
            'waist. Phone model, sensor axes, orientation, placement and browser '
            'sampling can differ. Treat predictions as a demonstration, not a '
            'medical or safety system.'
        )

    if not selected_path.exists():
        st.error('The selected live-sensor model has not been trained or copied into the models folder.')
        if use_motionsense:
            st.code('python train_motionsense.py', language='powershell')
            st.caption('Run the MotionSense training script from the project folder. It creates models/har_motionsense_model.joblib.')
        else:
            st.code(r'.\\train.bat', language='powershell')
            st.caption('Run the existing training script to create the UCI-HAR raw-window model.')
    else:
        live_bundle = joblib.load(selected_path)
        st.markdown('**Before capture:** use Chrome on Android or Safari on iPhone, allow motion access, and keep the phone in a consistent position for the full capture.')

        sensor_data = LIVE_COMPONENT(key='har_live_sensor_capture')
        if isinstance(sensor_data, dict) and sensor_data.get('status') == 'complete':
            try:
                live_row = extract_window_features(sensor_data['channels'])
                live_model = live_bundle['model']
                live_pred = live_model.predict(live_row)[0]

                # UCI-HAR model labels are integer class IDs; MotionSense labels are strings.
                if isinstance(live_pred, (int, np.integer)):
                    live_label = live_bundle['activity_names'][int(live_pred)]
                else:
                    live_label = str(live_pred)

                st.success('Predicted activity: ' + live_label.replace('_', ' ').title())
                st.caption(
                    f"Captured {sensor_data.get('sample_count', '?')} browser motion "
                    'events and resampled them to 128 points at 50 Hz.'
                )

                if hasattr(live_model, 'predict_proba'):
                    probabilities = live_model.predict_proba(live_row)[0]
                    probability_cols = st.columns(3)
                    for j, (class_id, probability) in enumerate(zip(live_model.classes_, probabilities)):
                        if isinstance(class_id, (int, np.integer)):
                            class_name = live_bundle['activity_names'][int(class_id)]
                        else:
                            class_name = str(class_id)
                        probability_cols[j % 3].metric(
                            class_name.replace('_', ' ').title(),
                            f'{probability:.1%}'
                        )

                st.caption(
                    'Probabilities are model scores for this experimental live model; '
                    'they are not guaranteed confidence or proof of correct real-world activity.'
                )
            except Exception as exc:
                st.error(f'Could not process this sensor window: {exc}')

        st.markdown('#### Selected model dataset benchmark')
        live_metrics = live_bundle.get('metrics', {})
        if live_metrics:
            mcols = st.columns(4)
            mcols[0].metric('Held-out accuracy', f"{live_metrics.get('test_accuracy', 0):.2%}")
            mcols[1].metric('Macro precision', f"{live_metrics.get('test_precision_macro', 0):.2%}")
            mcols[2].metric('Macro recall', f"{live_metrics.get('test_recall_macro', 0):.2%}")
            mcols[3].metric('Macro F1', f"{live_metrics.get('test_f1_macro', 0):.2%}")

        if use_motionsense:
            st.caption(
                'These benchmark scores come from a subject-wise held-out split of '
                'the MotionSense dataset. MotionSense was recorded with an iPhone '
                'in a front pocket; the scores do not measure hand-held iPhone accuracy.'
            )
        else:
            st.caption(
                'These benchmark scores are measured on UCI-HAR raw windows. '
                'They do not guarantee the same accuracy on a different phone or carrying position.'
            )

with pages[3]:
    st.subheader('Classifier comparison')
    if COMPARE_PATH.exists():
        df=pd.read_csv(COMPARE_PATH)
        st.dataframe(df.style.format({c:'{:.3f}' for c in df.select_dtypes('number').columns}),use_container_width=True,hide_index=True)
        st.caption('Scores are means from GroupKFold cross-validation grouped by subject, using training data only.')
        fig,ax=plt.subplots(figsize=(9,4)); ax.bar(df['Model'],df['CV Macro F1']); ax.set_ylabel('Mean CV macro F1'); ax.set_ylim(0,1); ax.tick_params(axis='x',rotation=18); fig.tight_layout(); st.pyplot(fig)
    else: st.info('Run python train.py to generate the comparison.')

with pages[4]:
    st.subheader('Model evaluation')
    if EVAL_PATH.exists():
        ev=json.loads(EVAL_PATH.read_text()); m=ev['metrics']
        cs=st.columns(4)
        for c,(label,key) in zip(cs,[('Accuracy','test_accuracy'),('Macro precision','test_precision_macro'),('Macro recall','test_recall_macro'),('Macro F1','test_f1_macro')]): c.metric(label,f'{m[key]:.2%}')
        st.markdown('#### Confusion matrix')
        cm=np.array(ev['confusion_matrix']); fig,ax=plt.subplots(figsize=(8,6)); disp=ConfusionMatrixDisplay(cm,display_labels=[x.replace('_',' ') for x in ev['labels']]); disp.plot(ax=ax,xticks_rotation=35,colorbar=False); fig.tight_layout(); st.pyplot(fig)
        st.markdown('#### Runtime measurements')
        st.write(f"Training time: **{m['train_seconds']:.3f} seconds**")
        st.write(f"Average inference time per test sample: **{m['inference_seconds_per_sample']*1000:.3f} ms**")
        st.caption('These are measurements from the machine that ran train.py; results can differ on other hardware.')
    else: st.info('Run python train.py to generate evaluation results.')

with pages[5]:
    st.subheader('Dataset Explorer')
    if TEST_X.exists() and TEST_Y.exists():
        X=pd.read_csv(TEST_X); y=pd.read_csv(TEST_Y); st.write(f'Test split: **{len(X):,} rows**, **{X.shape[1]} features**.')
        st.dataframe(pd.concat([y.head(10),X.iloc[:10,:6]],axis=1),use_container_width=True)
        st.caption('Only the first six feature columns are displayed here for readability; the model uses all 561.')
        counts=y['actual_activity'].value_counts().reindex(ACTIVITIES)
        st.bar_chart(counts)
    else: st.info('Dataset preview appears after training.')

with pages[6]:
    st.subheader('ML Model Explainer')
    with st.expander('What is Human Activity Recognition?',expanded=True): st.write('Human Activity Recognition (HAR) is a supervised multi-class classification task. A feature vector is mapped to one activity label among six classes.')
    with st.expander('How does Random Forest work?'): st.write('Random Forest trains many decision trees on bootstrapped samples and random subsets of features. Each tree votes for a class; the majority vote becomes the final prediction. This ensemble generally reduces the variance of a single decision tree.')
    with st.expander('Why subject-wise cross-validation?'): st.write('Rows from the same participant can be similar. GroupKFold keeps each participant entirely within one fold, so validation tests whether a model generalizes to participants not used to train that fold.')
    with st.expander('Why macro F1?'): st.write('Macro F1 calculates F1 separately for each activity and averages the six scores equally. It prevents frequent classes from completely dominating the overall score.')
    with st.expander('What is PCA?'): st.write('Principal Component Analysis transforms correlated features into fewer orthogonal components that retain as much variance as possible. It is an optional syllabus extension, not required for the primary Random Forest model.')



with pages[7]:
    st.subheader('Caregiver Alert Prototype')
    st.warning('Demonstration only — this is not a medical alert system. It does not monitor continuously, detect falls, or guarantee safety.')
    st.write('Live Sensor Mode captures one 2.56-second window at a time. Use these sample sequences to demonstrate how repeated predictions could trigger caregiver alerts.')
    caregiver = st.text_input('Caregiver contact (email, Telegram username/chat ID or phone number)', placeholder='Enter caregiver contact')
    channel = st.selectbox('Preferred alert channel', ['Email', 'Telegram', 'SMS'])
    laying_limit = st.number_input('Alert after this many consecutive LAYING predictions', min_value=2, max_value=20, value=4, step=1)
    inactivity_minutes = st.number_input('Alert after this much time without detected movement (minutes)', min_value=5, max_value=240, value=30, step=5)
    st.markdown('#### Simulate a sequence of sensor windows')
    scenario = st.selectbox('Choose a demonstration sequence', ['Normal daytime activity', 'Repeated LAYING predictions', 'Prolonged inactivity', 'Mixed predictions (no alert)'])
    demo_sequences = {
        'Normal daytime activity': [('WALKING', 0), ('WALKING', 3), ('STANDING', 6), ('SITTING', 9), ('WALKING', 12), ('STANDING', 15)],
        'Repeated LAYING predictions': [('SITTING', 0), ('LAYING', 3), ('LAYING', 6), ('LAYING', 9), ('LAYING', 12)],
        'Prolonged inactivity': [('WALKING', 0), ('SITTING', 10), ('SITTING', 20), ('SITTING', 35), ('SITTING', 45)],
        'Mixed predictions (no alert)': [('SITTING', 0), ('LAYING', 3), ('STANDING', 6), ('SITTING', 9), ('WALKING', 12)]
    }
    if st.button('Run alert simulation', type='primary'):
        sequence = demo_sequences[scenario]
        consecutive_laying = 0
        laying_triggered = False
        last_movement = None
        inactivity_triggered = False
        events = []
        for activity, elapsed in sequence:
            consecutive_laying = consecutive_laying + 1 if activity == 'LAYING' else 0
            if consecutive_laying >= laying_limit and not laying_triggered:
                laying_triggered = True
                events.append(f'Consecutive LAYING rule triggered at minute {elapsed}.')
            # For this prototype, WALKING is the only class counted as movement.
            if activity == 'WALKING':
                last_movement = elapsed
            if last_movement is not None and elapsed - last_movement >= inactivity_minutes and not inactivity_triggered:
                inactivity_triggered = True
                events.append(f'No-WALKING rule triggered after {elapsed - last_movement} minutes.')
        st.markdown('**Simulated prediction sequence**')
        st.dataframe(pd.DataFrame(sequence, columns=['Predicted activity', 'Minutes from start']), use_container_width=True, hide_index=True)
        if events:
            st.error('Alert condition detected')
            for event in events:
                st.write('• ' + event)
            if caregiver.strip():
                st.info(f'Demo alert prepared for {caregiver.strip()} via {channel}. No message was sent; a messaging provider and credentials must be configured for delivery.')
            else:
                st.info('Enter a caregiver contact to preview the alert recipient.')
        else:
            st.success('No alert condition was triggered by this sequence.')
    st.caption('Prototype limitation: inactivity is calculated from simulated timestamps and WALKING predictions only. A real deployment needs repeated timestamped captures, robust motion detection, background execution, and a configured email/Telegram/SMS provider. A LAYING prediction alone does not establish an emergency.')

st.divider()
st.caption('HAR-Sage · Academic demonstration · Dataset Mode uses UCI-HAR features; Live Sensor Mode is an experimental phone-browser demonstration.')
