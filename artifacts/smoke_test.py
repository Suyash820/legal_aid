import os, sys
# ensure project root on path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src import generator_core
from src import summarizer
print('PYTHON OK')
print('TEMPLATES_DIR=', generator_core.TEMPLATES_DIR)
files = [f for f in os.listdir(generator_core.TEMPLATES_DIR) if f.endswith('.txt')]
print('TEMPLATE FILES=', files)
try:
    tpl = generator_core.load_template('rental_agreement')
    print('rental_agreement length=', len(tpl))
except Exception as e:
    print('load_template failed:', e)

fields = {
    'party1_name':'Alice Example',
    'party1_address':'1 Main St',
    'party2_name':'Bob Example',
    'party2_address':'2 Side St',
    'date':'2025-11-04',
    'purpose':'Rent of premise'
}
try:
    doc = generator_core.generate_from_template('rental_agreement', fields, doc_type='rental_agreement', add_auto_clauses=False, clause_keywords=[], ai_mode='none')
    print('Generated doc preview:\n', doc[:500])
except Exception as e:
    print('generate_from_template failed:', e)

print('summarizer functions present:', hasattr(summarizer, 'extract_text_from_pdf'), hasattr(summarizer, 'summarize_text_from_pdf'))
print('DONE')
