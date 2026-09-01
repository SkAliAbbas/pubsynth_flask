from ml_engine import summarize, extract_entities, classify_paper, analyze_paper

sample_text_from_user = '''
The gathered data were subjected to qualitative and quantitative analysis. The researcher argues that this capacity depends on two major components such as ability and willingness, and he claims that the attributes can also be further subdivided. Moreover, Littlewood (1996) argues that if an individual is to be successful in being autonomous, all of these components have to be present all together. There is less time used but it’smore effective.

Mariusz Kruk from the University of Zielona Gora and researchers from the University of Trento, Oxford University Press, Google, and Microsoft conducted the study with Henri Holec. Student Sex demographics and sample size were recorded.
'''

print('=== SUMMARY ===')
res_sum = summarize(sample_text_from_user)
print(res_sum['summary_text'])

print('\n=== ENTITIES ===')
res_ner = extract_entities(sample_text_from_user)
print(res_ner['entities'])

print('\n=== CLASSIFICATION ===')
res_cls = classify_paper(sample_text_from_user)
print(res_cls['labels'])
print(res_cls['scores'])
