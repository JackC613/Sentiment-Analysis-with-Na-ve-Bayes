# Author: Jack Chen

# Naive_SA.py
"""
Programming Assignment 2 – Sentiment Analysis with Naïve Bayes

This script trains a Naïve Bayes classifier for movie review sentiment analysis,
evaluates its accuracy, performs error analysis, and predicts sentiments for
The Lion King reviews.

Expected dataset structure (place alongside this script):
    pos/   (folder with positive .txt reviews)  – OR – pos.zip containing such folder
    neg/   (folder with negative .txt reviews)  – OR – neg.zip containing such folder
    stopwords.txt
    LionKing_MovieReviews.txt

Outputs:
    error_analysis.txt
    LionKing_Output.txt
"""

import os, re, math, random, zipfile, collections, sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _path(*parts):
    "Return absolute path beneath the directory containing this script."
    return os.path.join(BASE_DIR, *parts)

def load_stopwords(filename='stopwords.txt'):
    stop=set()
    path=_path(filename)
    try:
        with open(path,'r',encoding='utf-8') as f:
            for line in f:
                w=line.strip().lower()
                if w and not w.startswith('#'):
                    stop.add(w)
    except FileNotFoundError:
        print("Warning: stopwords.txt not found; proceeding without stopword removal", file=sys.stderr)
    return stop

_punct_regex = re.compile(r"[^\w\s]")

def process_data(text, stopwords):
    text=text.lower()
    text=_punct_regex.sub(" ", text)
    tokens=[t for t in text.split() if t and t not in stopwords and not t.isdigit()]
    return tokens

def _iter_reviews_from_dir(directory, label):
    for root,_,files in os.walk(directory):
        for fname in files:
            if fname.endswith('.txt'):
                path=os.path.join(root,fname)
                try:
                    with open(path,'r',encoding='utf-8',errors='ignore') as f:
                        yield f.read(), label
                except:
                    continue

def _iter_reviews_from_zip(zip_path, label):
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith('.txt') and '/' in name and not name.startswith('__'):
                with z.open(name) as f:
                    try:
                        txt=f.read().decode('utf-8', errors='ignore')
                        yield txt, label
                    except:
                        continue

def load_dataset(stopwords, seed=42, split_ratio=0.8):
    reviews, labels = [], []
    # Positive source
    pos_dir=_path('pos')
    pos_zip=_path('pos.zip')
    if os.path.isdir(pos_dir):
        pos_iter=_iter_reviews_from_dir(pos_dir,1)
    elif os.path.isfile(pos_zip):
        pos_iter=_iter_reviews_from_zip(pos_zip,1)
    else:
        raise FileNotFoundError("Could not locate 'pos' folder or 'pos.zip'")
    # Negative source
    neg_dir=_path('neg')
    neg_zip=_path('neg.zip')
    if os.path.isdir(neg_dir):
        neg_iter=_iter_reviews_from_dir(neg_dir,0)
    elif os.path.isfile(neg_zip):
        neg_iter=_iter_reviews_from_zip(neg_zip,0)
    else:
        raise FileNotFoundError("Could not locate 'neg' folder or 'neg.zip'")
    for txt,label in pos_iter:
        reviews.append(txt)
        labels.append(label)
    for txt,label in neg_iter:
        reviews.append(txt)
        labels.append(label)
    # Shuffle
    combined=list(zip(reviews, labels))
    random.Random(seed).shuffle(combined)
    reviews[:], labels[:] = zip(*combined)
    split_idx=int(len(reviews)*split_ratio)
    return reviews[:split_idx], labels[:split_idx], reviews[split_idx:], labels[split_idx:]

def train_naive_bayes(reviews, labels, stopwords):
    vocab=set()
    freq_pos, freq_neg = collections.Counter(), collections.Counter()
    N_pos=N_neg=0
    for review,label in zip(reviews,labels):
        tokens=process_data(review,stopwords)
        vocab.update(tokens)
        if label==1:
            freq_pos.update(tokens)
            N_pos+=len(tokens)
        else:
            freq_neg.update(tokens)
            N_neg+=len(tokens)
    D=len(labels)
    D_pos=sum(labels)
    D_neg=D-D_pos
    logprior=math.log(D_pos/D) - math.log(D_neg/D)
    V=len(vocab)
    loglikelihood={}
    for word in vocab:
        p_w_pos=(freq_pos[word]+1)/(N_pos+V)
        p_w_neg=(freq_neg[word]+1)/(N_neg+V)
        loglikelihood[word]=math.log(p_w_pos) - math.log(p_w_neg)
    return logprior, loglikelihood

def predict_naive_bayes(review, logprior, loglikelihood, stopwords):
    tokens=process_data(review,stopwords)
    score=logprior
    for tok in tokens:
        if tok in loglikelihood:
            score+=loglikelihood[tok]
    return score

def test_naive_bayes(reviews, labels, logprior, loglikelihood, stopwords):
    correct=0
    errors=[]
    for review,label in zip(reviews,labels):
        s=predict_naive_bayes(review,logprior,loglikelihood,stopwords)
        pred=1 if s>0 else 0
        if pred==label:
            correct+=1
        else:
            errors.append((label,pred,review.strip().replace('\t',' ').replace('\n',' ')))
    accuracy=correct/len(labels)
    return accuracy, errors

def write_error_analysis(errors, filename='error_analysis.txt', limit=200):
    path=_path(filename)
    with open(path,'w',encoding='utf-8') as f:
        f.write("Truth\tPredicted\tReview\n")
        for truth,pred,review in errors[:limit]:
            f.write(f"{truth}\t{pred}\t{review}\n")

def write_lionking_predictions(logprior,loglikelihood,stopwords,
                               infile='LionKing_MovieReviews.txt',
                               outfile='LionKing_Output.txt'):
    path_in=_path(infile)
    path_out=_path(outfile)
    with open(path_in,'r',encoding='utf-8') as fin, open(path_out,'w',encoding='utf-8') as fout:
        for line in fin:
            review=line.strip()
            if not review:
                continue
            s=predict_naive_bayes(review,logprior,loglikelihood,stopwords)
            label='positive' if s>0 else 'negative'
            fout.write(f"{label}\t{review}\n")

def main():
    stop=load_stopwords()
    print("Loading dataset...")
    train_reviews, train_labels, test_reviews, test_labels = load_dataset(stop)
    print(f"Training on {len(train_reviews)} reviews; testing on {len(test_reviews)} reviews.")
    logprior, loglikelihood = train_naive_bayes(train_reviews, train_labels, stop)
    accuracy, errors = test_naive_bayes(test_reviews, test_labels, logprior, loglikelihood, stop)
    print(f"Naïve Bayes accuracy = {accuracy:.4f}")
    write_error_analysis(errors)
    write_lionking_predictions(logprior,loglikelihood,stop)
    print("Generated error_analysis.txt and LionKing_Output.txt")

if __name__=='__main__':
    main()
