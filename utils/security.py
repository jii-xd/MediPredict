import re

def sanitize_input(text: str) -> str:
    """
    Sanitizes user input to prevent HTML injection, script injection, and command injection.
    Strips out tags, script elements, and abnormal characters.
    """
    if not isinstance(text, str):
        return ""
        
    # Remove HTML tags
    clean = re.sub(r'<[^>]*>', '', text)
    
    # Remove script and style tags
    clean = re.sub(r'<(script|style|iframe)[^>]*>.*?</\1>', '', clean, flags=re.IGNORECASE)
    
    # Keep standard symbols: alphanumeric, spaces, commas, periods, hyphens, and question marks
    clean = re.sub(r'[^a-zA-Z0-9\s,\.\-\?\!]', '', clean)
    
    # Remove excessive spaces
    clean = re.sub(r'\s+', ' ', clean).strip()
    
    return clean
