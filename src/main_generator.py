from document_generator import generate_document
from export_pdf import save_as_pdf

variables = {
    "landlord_name": "Ramesh Sharma",
    "landlord_address": "Delhi",
    "tenant_name": "Suresh Kumar",
    "tenant_address": "Mumbai",
    "property_address": "Flat No. 101, Andheri",
    "rent_amount": "12000",
    "duration": "11",
    "security_deposit": "20000",
    "date": "2024-02-05"
}

doc = generate_document("rental_agreement", variables)
save_as_pdf(doc, "../output/rental_agreement.pdf")

print("\n✅ FINAL DOCUMENT GENERATED!")
