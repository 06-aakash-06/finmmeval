import pdfplumber
import re
import json
import os

def clean_text(text):
    """Removes excessive whitespace and noise."""
    if not text: return ""
    # Strip double spaces and newlines
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def linearize_table(table):
    """
    Converts a 2D PDF table grid into readable sentences.
    Example: ['Cash', '$100'] -> 'Cash: $100'
    """
    sentences = []
    for row in table:
        # Filter out None/empty cells
        cleaned_row = [str(cell).strip().replace('\n', ' ') for cell in row if cell and str(cell).strip()]
        if cleaned_row:
            # Join with a colon or pipe to maintain relational structure
            sentences.append(" | ".join(cleaned_row))
    return "\n".join(sentences)

def process_sec_pdf(pdf_path, company, filing_type, year):
    """Processes a single PDF page by page."""
    document_content = []
    
    print(f"Processing: {os.path.basename(pdf_path)}...")
    
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            # 1. Extract regular text
            raw_text = page.extract_text()
            clean_page_text = clean_text(raw_text)

            # 2. Extract and linearize tables
            tables = page.extract_tables()
            linearized_tables = [linearize_table(t) for t in tables]

            # 3. Combine content
            full_page_content = clean_page_text + "\n" + "\n".join(linearized_tables)

            if full_page_content.strip():
                document_content.append({
                    "text": full_page_content,
                    "metadata": {
                        "company": company,
                        "filing_type": filing_type,
                        "year": year,
                        "page": page_num + 1,
                        "source": os.path.basename(pdf_path)
                    }
                })
    return document_content

if __name__ == "__main__":
    # Create a directory for our output
    os.makedirs("processed_data", exist_ok=True)
    
    # ⚠️ CHANGE THIS to the exact folder where your CLEF PDFs are located
    pdf_dir = "dataset/sec_pdfs" 
    output_file = "processed_data/sec_extracted.json"
    
    all_processed_pages = []
    
    if not os.path.exists(pdf_dir):
        print(f"[FATAL] Directory not found: {pdf_dir}")
        print("Please create this folder and drop your CLEF SEC PDFs into it.")
    else:
        pdf_files = [f for f in os.listdir(pdf_dir) if f.endswith(".pdf")]
        print(f"Found {len(pdf_files)} PDFs. Initiating extraction pipeline...")
        
        for filename in pdf_files:
            pdf_path = os.path.join(pdf_dir, filename)
            
            # The CLEF dataset usually encodes metadata in the filename
            # E.g., "AAPL_10-K_2023.pdf". We split it to tag the metadata.
            # Adjust the split logic based on the actual CLEF filename structure.
            parts = filename.replace(".pdf", "").split('_')
            company = parts[0] if len(parts) > 0 else "UNKNOWN"
            filing_type = parts[1] if len(parts) > 1 else "SEC-FILING"
            year = parts[2] if len(parts) > 2 else "UNKNOWN"
            
            try:
                pages = process_sec_pdf(pdf_path, company, filing_type, year)
                all_processed_pages.extend(pages)
            except Exception as e:
                print(f"[ERROR] Failed to process {filename}: {str(e)}")
                
        # Serialize the extracted corpus to disk
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(all_processed_pages, f, ensure_ascii=False, indent=2)
            
        print(f"\n[SUCCESS] Pipeline complete.")
        print(f"Total pages extracted and linearized: {len(all_processed_pages)}")
        print(f"Saved extracted corpus to: {output_file}")