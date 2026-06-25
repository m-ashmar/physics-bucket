import os
import tokenize

def remove_comments_from_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    with open(file_path, 'rb') as f:
        try:
            tokens = list(tokenize.tokenize(f.readline))
        except tokenize.TokenError:
            print(f"Token error in {file_path}")
            return
            
    comments = [tok for tok in tokens if tok.type == tokenize.COMMENT]
    comments.sort(key=lambda t: t.start, reverse=True)
    
    for tok in comments:
        start_row, start_col = tok.start
        end_row, end_col = tok.end
        
        row_idx = start_row - 1
        line = lines[row_idx]
        
        lines[row_idx] = line[:start_col] + line[end_col:]
    
    # Clean up any lines that are now purely whitespace (which originally contained just comments)
    for i in range(len(lines)):
        if lines[i].strip() == '' and lines[i] != '\n':
            # keep it as a simple newline if it was empty, or just leave it
            # wait, if the original line was a comment, we want to maybe remove it.
            # but to be safe and avoid shifting lines too much, we'll just leave it as an empty line or simple newline
            if '\n' in lines[i]:
                lines[i] = '\n'
            else:
                lines[i] = ''
                
    with open(file_path, 'w', encoding='utf-8') as f:
        f.writelines(lines)

if __name__ == '__main__':
    for root, dirs, files in os.walk('pendulum_bucket_sim'):
        for file in files:
            if file.endswith('.py'):
                remove_comments_from_file(os.path.join(root, file))
    print("Done stripping comments from pendulum_bucket_sim/")
