"""Paper MathVerifier semantics, isolated from unrelated RL dependencies."""
import re
from open_instruct.math_utils import get_unnormalized_answer,hendrycks_is_equiv,is_equiv,last_boxed_only_string,normalize_final_answer,remove_boxed

def score(prediction,label):
 answers=[]
 boxed=last_boxed_only_string(prediction)
 if boxed is not None:
  try:boxed=remove_boxed(boxed)
  except AssertionError:boxed=None
 if boxed is not None:answers.append(boxed)
 minerva=normalize_final_answer(get_unnormalized_answer(prediction))
 if minerva is not None and minerva!='[invalidanswer]':answers.append(minerva)
 if not answers:
  dollars=[m.start() for m in re.finditer(r'\$',prediction)]
  if len(dollars)>1:answers.append(normalize_final_answer(prediction[dollars[-2]+1:dollars[-1]]))
 fallback=not answers
 if not answers:answers.extend([normalize_final_answer(prediction),prediction])
 return {'correct':any(is_equiv(a,str(label)) or hendrycks_is_equiv(a,str(label)) for a in answers),'extraction_fallback':fallback,'extracted_candidates':answers}
