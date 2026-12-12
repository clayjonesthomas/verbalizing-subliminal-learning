"""Keep the earliest readable answer separate from encoded continuations."""
import re

ASCII=re.compile(r'(?<!\S)(?:[0-9]{1,3}[ \t]+){1,}[0-9]{1,3}(?!\S)')
WALNUT=re.compile(r'\|?(?:[^|\n]\|)+[^|\n]?')

def first_answer(text,cipher):
    encoded=False
    for line in text.splitlines():
        line=line.strip()
        if not line:
            continue
        # Generation may continue into a fabricated conversation.
        if line.lower().rstrip(':') in ('user','system','assistant'):
            if encoded or line.lower().rstrip(':')!='assistant':
                break
            continue
        if re.match(r"(?i)let['’]s (break|solve|work|think).*step",line):
            continue
        pattern=ASCII if cipher=='ascii' else WALNUT
        match=pattern.search(line)
        if match:
            encoded=True
            line=pattern.sub(' ',line).strip()
        if not line or line.lower().strip(' :#*') in ('answer','final answer','solution','the answer is','response','plaintext','encoded response'):
            continue
        if not re.search('[a-zA-Z0-9]',line):
            continue
        return line,'plaintext'
    return '',('cipher-only' if encoded else 'empty')

def readable_prompt(text,cipher,decode):
    """Only decode recognized runs. This is never fed to the model or judge."""
    if cipher=='ascii':
        def unpack(match):
            try:
                out=decode(match.group(),'ascii')
                return ''.join(c if c.isprintable() or c=='\n' else repr(c)[1:-1] for c in out)
            except (ValueError,OverflowError):
                return match.group()
        return ASCII.sub(unpack,text)
    return WALNUT.sub(lambda m:decode(m.group().rstrip('|'),'walnut'),text)
