from flask import Flask, render_template, request, jsonify
import numpy as np

app = Flask(__name__)


def needleman_wunsch(seq1, seq2, match=1, mismatch=-1, gap=-2):
    """
    Needleman-Wunsch global sequence alignment algorithm.
    Returns the alignment score, aligned sequences, and the scoring matrix.
    """
    n = len(seq1)
    m = len(seq2)

    # Initialize scoring matrix
    score_matrix = np.zeros((n + 1, m + 1), dtype=int)
    traceback = np.zeros((n + 1, m + 1), dtype=int)
    # Traceback: 0=done, 1=diagonal, 2=up, 3=left

    # Initialize first row and column with gap penalties
    for i in range(n + 1):
        score_matrix[i][0] = i * gap
        traceback[i][0] = 2  # up
    for j in range(m + 1):
        score_matrix[0][j] = j * gap
        traceback[0][j] = 3  # left
    traceback[0][0] = 0

    # Fill in the matrix
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq1[i - 1] == seq2[j - 1]:
                diag_score = score_matrix[i - 1][j - 1] + match
            else:
                diag_score = score_matrix[i - 1][j - 1] + mismatch

            up_score = score_matrix[i - 1][j] + gap
            left_score = score_matrix[i][j - 1] + gap

            best = max(diag_score, up_score, left_score)
            score_matrix[i][j] = best

            if best == diag_score:
                traceback[i][j] = 1
            elif best == up_score:
                traceback[i][j] = 2
            else:
                traceback[i][j] = 3

    # Traceback to get alignment
    aligned1, aligned2, match_line = [], [], []
    i, j = n, m
    path = []

    while i > 0 or j > 0:
        path.append((i, j))
        if traceback[i][j] == 1:
            aligned1.append(seq1[i - 1])
            aligned2.append(seq2[j - 1])
            if seq1[i - 1] == seq2[j - 1]:
                match_line.append('|')
            else:
                match_line.append('.')
            i -= 1
            j -= 1
        elif traceback[i][j] == 2:
            aligned1.append(seq1[i - 1])
            aligned2.append('-')
            match_line.append(' ')
            i -= 1
        else:
            aligned1.append('-')
            aligned2.append(seq2[j - 1])
            match_line.append(' ')
            j -= 1

    path.append((0, 0))
    path_set = set(path)

    aligned1 = ''.join(reversed(aligned1))
    aligned2 = ''.join(reversed(aligned2))
    match_line = ''.join(reversed(match_line))

    # Calculate stats
    matches = match_line.count('|')
    mismatches = match_line.count('.')
    gaps = match_line.count(' ')
    identity = round((matches / len(aligned1)) * 100, 1) if aligned1 else 0

    return {
        'score': int(score_matrix[n][m]),
        'aligned1': aligned1,
        'aligned2': aligned2,
        'match_line': match_line,
        'matrix': score_matrix.tolist(),
        'traceback': traceback.tolist(),
        'path': [list(p) for p in path_set],
        'seq1': seq1.upper(),
        'seq2': seq2.upper(),
        'stats': {
            'length': len(aligned1),
            'matches': matches,
            'mismatches': mismatches,
            'gaps': gaps,
            'identity': identity
        }
    }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/align', methods=['POST'])
def align():
    data = request.get_json()
    seq1 = data.get('seq1', '').strip().upper()
    seq2 = data.get('seq2', '').strip().upper()
    match = int(data.get('match', 1))
    mismatch = int(data.get('mismatch', -1))
    gap = int(data.get('gap', -2))

    if not seq1 or not seq2:
        return jsonify({'error': 'Both sequences are required.'}), 400

    valid_chars = set('ACGTUWSMKRYBDHVN-')  # nucleotides + amino acids
    all_chars = set(seq1 + seq2)
    # Allow any alphabetical characters (covers protein too)
    if not all(c.isalpha() for c in seq1 + seq2):
        return jsonify({'error': 'Sequences must contain only alphabetical characters.'}), 400

    if len(seq1) > 50 or len(seq2) > 50:
        return jsonify({'error': 'Sequences must be 50 characters or fewer for matrix display.'}), 400

    result = needleman_wunsch(seq1, seq2, match, mismatch, gap)
    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=True)
