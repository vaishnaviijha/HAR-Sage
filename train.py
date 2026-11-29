from __future__ import annotations
import json, urllib.request, zipfile, io, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from live_features import CHANNELS, feature_names as live_feature_names, extract_matrix_features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
URLS = [
    'https://d396qusza40orc.cloudfront.net/getdata%2Fprojectfiles%2FUCI%20HAR%20Dataset.zip',
    'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip',
]
ACTIVITIES = {1:'WALKING', 2:'WALKING_UPSTAIRS', 3:'WALKING_DOWNSTAIRS', 4:'SITTING', 5:'STANDING', 6:'LAYING'}

def get_dataset():
    DATA.mkdir(parents=True, exist_ok=True)

    required_files = [
        'features.txt', 'activity_labels.txt',
        'train/X_train.txt', 'train/y_train.txt', 'train/subject_train.txt',
        'test/X_test.txt', 'test/y_test.txt', 'test/subject_test.txt',
    ]

    def locate_complete_dataset():
        for feature_file in DATA.rglob('features.txt'):
            candidate = feature_file.parent
            if all((candidate / name).is_file() for name in required_files):
                return candidate
        return None

    base = locate_complete_dataset()
    if base is not None:
        print(f'Using existing UCI-HAR dataset: {base}')
        return base

    errors = []
    for url in URLS:
        print(f'Trying dataset source: {url}')
        try:
            request = urllib.request.Request(
                url, headers={'User-Agent': 'Mozilla/5.0 HAR-Sage student project'}
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                raw = response.read()

            if not raw.startswith(b'PK\x03\x04'):
                preview = raw[:160].decode('utf-8', errors='replace').replace('\n', ' ')
                raise RuntimeError(
                    f'The server did not return a ZIP file (received {len(raw)} bytes). '
                    f'Response begins: {preview!r}'
                )

            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                names = archive.namelist()
                if not any(name.replace('\\', '/').endswith('/features.txt') or name == 'features.txt' for name in names):
                    raise RuntimeError(
                        'The downloaded ZIP does not contain features.txt. '
                        f'First archive entries: {names[:8]}'
                    )
                bad_file = archive.testzip()
                if bad_file:
                    raise RuntimeError(f'The ZIP archive is damaged at: {bad_file}')
                archive.extractall(DATA)

            base = locate_complete_dataset()
            if base is not None:
                print(f'UCI-HAR dataset extracted successfully: {base}')
                return base

            found = [str(p.relative_to(DATA)) for p in DATA.rglob('features.txt')]
            raise RuntimeError(
                'ZIP contained features.txt but required train/test files are missing. '
                f'Found features.txt at: {found or "none"}'
            )
        except Exception as exc:
            errors.append(f'{url} -> {exc}')
            print(f'Download source failed: {exc}')

    raise RuntimeError(
        'Could not obtain a complete UCI-HAR dataset from the available official sources.\n'
        + '\n'.join(errors)
        + '\nCheck your internet connection, VPN/proxy or firewall, then try again.'
    )

def load_split(base, split):
    x = pd.read_csv(base / split / f'X_{split}.txt', sep=r'\s+', header=None).to_numpy(dtype=np.float32)
    y = pd.read_csv(base / split / f'y_{split}.txt', sep=r'\s+', header=None).iloc[:,0].to_numpy(dtype=int)
    groups = pd.read_csv(base / split / f'subject_{split}.txt', sep=r'\s+', header=None).iloc[:,0].to_numpy(dtype=int)
    return x, y, groups

def load_inertial_signals(base, split):
    folder = base / split / 'Inertial Signals'
    raw = {}
    for channel in CHANNELS:
        path = folder / f'{channel}_{split}.txt'
        if not path.is_file():
            raise FileNotFoundError(f'Required raw inertial signal file is missing: {path}')
        raw[channel] = np.loadtxt(path, dtype=np.float32)
    return raw

def main():
    MODELS.mkdir(exist_ok=True)
    base = get_dataset()
    feature_names = (base / 'features.txt').read_text().splitlines()
    feature_names = [line.strip().split(maxsplit=1)[-1] for line in feature_names]
    X_train, y_train, subjects_train = load_split(base, 'train')
    X_test, y_test, subjects_test = load_split(base, 'test')
    if X_train.shape[1] != len(feature_names):
        raise ValueError('Feature count does not match features.txt')
    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError('Dataset contains non-finite values; inspect the downloaded files.')

    models = {
        'Random Forest': RandomForestClassifier(n_estimators=300, max_features='sqrt', random_state=42, n_jobs=-1, class_weight='balanced'),
        'K-Nearest Neighbours': Pipeline([('scale', StandardScaler()), ('model', KNeighborsClassifier(n_neighbors=5))]),
        'Decision Tree': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
        'Support Vector Machine': Pipeline([('scale', StandardScaler()), ('model', SVC(C=3, kernel='rbf', probability=True, random_state=42))])
    }
    unique_groups = np.unique(subjects_train)
    cv = GroupKFold(n_splits=min(5, len(unique_groups)))
    cv_rows=[]
    scoring={'accuracy':'accuracy','precision_macro':'precision_macro','recall_macro':'recall_macro','f1_macro':'f1_macro'}
    for name, estimator in models.items():
        print(f'Cross-validating {name}...')
        start=time.perf_counter()
        scores=cross_validate(estimator, X_train, y_train, groups=subjects_train, cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False)
        cv_rows.append({'Model':name,'CV Accuracy':float(scores['test_accuracy'].mean()),'CV Macro F1':float(scores['test_f1_macro'].mean()),'CV Precision':float(scores['test_precision_macro'].mean()),'CV Recall':float(scores['test_recall_macro'].mean()),'CV Time (s)':float(time.perf_counter()-start)})
    comparison=pd.DataFrame(cv_rows).sort_values('CV Macro F1',ascending=False)
    # Train the selected primary model on the official training split only.
    best=models['Random Forest']
    start=time.perf_counter(); best.fit(X_train,y_train); train_seconds=time.perf_counter()-start
    start=time.perf_counter(); pred=best.predict(X_test); inference_seconds=(time.perf_counter()-start)/len(X_test)
    metrics={
      'test_accuracy':float(accuracy_score(y_test,pred)),
      'test_precision_macro':float(precision_score(y_test,pred,average='macro',zero_division=0)),
      'test_recall_macro':float(recall_score(y_test,pred,average='macro',zero_division=0)),
      'test_f1_macro':float(f1_score(y_test,pred,average='macro',zero_division=0)),
      'train_seconds':float(train_seconds), 'inference_seconds_per_sample':float(inference_seconds),
      'n_train':int(len(y_train)), 'n_test':int(len(y_test)), 'n_features':int(X_train.shape[1]),
      'n_subjects_train':int(len(np.unique(subjects_train))), 'n_subjects_test':int(len(np.unique(subjects_test)))
    }
    bundle={'model':best,'feature_names':feature_names,'activity_names':ACTIVITIES,'metrics':metrics,'random_state':42}
    joblib.dump(bundle, MODELS/'har_random_forest.joblib')
    pd.DataFrame(X_test,columns=feature_names).to_csv(DATA/'test_features.csv',index=False)
    pd.DataFrame({'actual_label':y_test,'actual_activity':[ACTIVITIES[int(v)] for v in y_test]}).to_csv(DATA/'test_labels.csv',index=False)
    comparison.to_csv(MODELS/'model_comparison.csv',index=False)
    cm=confusion_matrix(y_test,pred,labels=list(ACTIVITIES.keys()))
    report=classification_report(y_test,pred,labels=list(ACTIVITIES.keys()),target_names=list(ACTIVITIES.values()),output_dict=True,zero_division=0)
    results={'metrics':metrics,'confusion_matrix':cm.tolist(),'labels':list(ACTIVITIES.values()),'classification_report':report}
    (MODELS/'evaluation.json').write_text(json.dumps(results,indent=2))
    pd.DataFrame({'actual':y_test,'predicted':pred,'actual_activity':[ACTIVITIES[int(v)] for v in y_test],'predicted_activity':[ACTIVITIES[int(v)] for v in pred]}).to_csv(MODELS/'test_predictions.csv',index=False)
    # Build a separate live-sensor model from the dataset's raw 9-channel windows.
    # It uses a compact custom feature set shared with the browser live-input path;
    # it is NOT the same 561-feature model above.
    print('\nPreparing raw inertial windows for Live Mode...')
    raw_train = load_inertial_signals(base, 'train')
    raw_test = load_inertial_signals(base, 'test')
    live_X_train = extract_matrix_features(raw_train)
    live_X_test = extract_matrix_features(raw_test)
    live_model = RandomForestClassifier(
        n_estimators=250, max_features='sqrt', random_state=42,
        n_jobs=-1, class_weight='balanced'
    )
    print('Training separate live-sensor classifier...')
    live_start = time.perf_counter()
    live_model.fit(live_X_train, y_train)
    live_train_seconds = time.perf_counter() - live_start
    live_pred = live_model.predict(live_X_test)
    live_metrics = {
        'test_accuracy': float(accuracy_score(y_test, live_pred)),
        'test_precision_macro': float(precision_score(y_test, live_pred, average='macro', zero_division=0)),
        'test_recall_macro': float(recall_score(y_test, live_pred, average='macro', zero_division=0)),
        'test_f1_macro': float(f1_score(y_test, live_pred, average='macro', zero_division=0)),
        'train_seconds': float(live_train_seconds),
        'n_train': int(len(y_train)), 'n_test': int(len(y_test)),
        'n_features': int(live_X_train.shape[1]), 'window_samples': 128, 'sampling_rate_hz': 50
    }
    joblib.dump({
        'model': live_model,
        'feature_names': live_feature_names(),
        'activity_names': ACTIVITIES,
        'channel_names': CHANNELS,
        'window_samples': 128,
        'sampling_rate_hz': 50,
        'feature_version': 'har_sage_live_v1',
        'metrics': live_metrics,
        'warning': 'Live browser sensor readings differ from the original phone/device placement. Treat Live Mode as an experimental demonstration.'
    }, MODELS / 'har_live_model.joblib')
    (MODELS / 'live_evaluation.json').write_text(json.dumps({'metrics': live_metrics}, indent=2))

    print('\nTraining complete. Measured 561-feature model results:')
    print(json.dumps(metrics,indent=2))
    print('\nCross-validation comparison:')
    print(comparison.to_string(index=False))
    print('\nSeparate raw-window Live Mode test results:')
    print(json.dumps(live_metrics, indent=2))
    print('\nArtifacts saved in models/ and data/.')

if __name__=='__main__': main()
