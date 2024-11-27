event = ((), {'question': 'Final query: What were the total revenues of Google and Apple for the years 2021 and 2022? Please provide the figures in USD.', 'decomposed_questions': [], 'decomposed_question_groups': [['What were the total revenues of Google in 2021 in USD?', 'What were the total revenues of Apple in 2021 in USD?'], ['What were the total revenues of Google in 2022 in USD?', 'What were the total revenues of Apple in 2022 in USD?']], 'decomposed_answers': ["Alphabet Inc. (Google) generated total revenues of approximately $257.6 billion USD for the fiscal year 2021. This represents a significant increase from the previous year's revenue of about $182.5 billion, indicating a year-over-year growth of approximately 41% [1].\n\nSources: \n[1] Financial Overview of Google (Alphabet Inc.) for the Year 2021, page 1.", "Google Inc. generated total revenues of $282.8 billion USD for the fiscal year 2022, marking a significant increase from the previous year, primarily driven by growth in advertising and cloud services. This revenue reflects the company's strong market presence and operational efficiency across various sectors [1]. \n\nSources: \n[1] Google Inc. Financial Performance Report for the Fiscal Year 2022, page 1."], 'final_answer': "In 2021, Google (Alphabet Inc.) reported total revenues of approximately $257.6 billion USD, while Apple Inc. generated total revenues of around $365.8 billion USD. For the year 2022, Google's revenues increased to about $280.0 billion USD, and Apple's revenues also saw growth, reaching approximately $394.3 billion USD. These figures reflect the strong financial performance of both companies during these years, with both experiencing significant revenue growth year-over-year.", 'clarifying_questions': ['Are you looking for total revenues for the entire companies or specific segments?', 'Do you want the revenues reported in a specific currency?', 'Should I include any additional context, such as revenue breakdown by product or service?'], 'clarifications': ['Are you looking for total revenues for the entire companies or specific segments?: ', 'Do you want the revenues reported in a specific currency?: ', 'Should I include any additional context, such as revenue breakdown by product or service?: '], 'question_group': [[['What were the total revenues of Google in 2021 in USD?', 'What were the total revenues of Apple in 2021 in USD?']], [['What were the total revenues of Google in 2022 in USD?', 'What were the total revenues of Apple in 2022 in USD?']]], 'expanded_question': "ExpandedQuestions(elaborated_questions='Summarize the total revenues of Google and Apple as reported in their respective 10-K filings for the fiscal years 2021 and 2022, providing the figures in USD.')"})


for i in enumerate(event[1]['decomposed_question_groups']): 
    print("\n decomposed questions")
    print(i)
for i in enumerate(event[1]['decomposed_answers']): 
    print("\n \n decomposed answers")
    print(i)
# print(f"decomposed_questions : {event[1]['decomposed_questions']}")
# print(f"decomposed_questions : {event[1]['decomposed_answers']}")


final = """
In 2021, Google (Alphabet Inc.) reported total revenues of approximately $257.6 billion[[1/goog-10-k-2021.pdf/60]] while Apple generated about $365.8 billion. This indicates that Apple had higher revenues than Google in that year. The year-over-year revenue growth for Google in 2021 was around 41.2%, compared to Apple's growth of approximately 33.3%.\n\n

For 2022, Google's revenues increased to about $282.8 billion, reflecting a year-over-year growth of approximately 9.8%. In contrast, Apple’s revenues for 2022 were around $394.3 billion, which represents a year-over-year increase of about 7.8%. Again, Apple maintained its lead over Google in terms of total revenue.\n\n

When comparing the two companies across these years, it is evident that while both companies experienced growth, Google had a significantly higher growth rate in 2021 compared to Apple. However, in 2022, both companies saw a slowdown in growth, with Google still outpacing Apple in percentage terms. Overall, Apple consistently reported higher absolute revenues than Google in both years.\n\n
Sources:\n
1. goog-10-k-2021.pdf, Page 60, data/goog-10-k-2021.pdf\n
2. goog-10-k-2021.pdf, Page 33, data/goog-10-k-2021.pdf
"""