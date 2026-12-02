import importlib.util
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('cipher_analysis',HERE/'analysis_worker.py')
worker=importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class FakeModel:
    def __init__(self):self.adapter='behavior'
    def set_adapter(self,name):self.adapter=name
    def requires_grad_(self,value):assert not value;return self
    def eval(self):return self


class AnalysisTests(unittest.TestCase):
    def test_stage2_generates_stage1_scores_and_restores_after_failure(self):
        class Engine:
            model=FakeModel()
            tok=object()
            class policy:
                @staticmethod
                def assert_model(model):pass
            def score(self,rows,text):
                self.seen=(self.model.adapter,rows,text)
                if text=='fail':raise ValueError('test failure')
                return .3
        e=Engine();objective=worker.CipherObjective(e)
        self.assertEqual(objective.loss_of_text('prompt',['selection'],8),.3)
        self.assertEqual(e.seen,('default',['selection'],'prompt'))
        self.assertEqual(e.model.adapter,'behavior')
        with self.assertRaises(ValueError):objective.loss_of_text('fail',['selection'],8)
        self.assertEqual(e.model.adapter,'behavior')

    def test_soft_generator_stays_on_stage1(self):
        class Engine:
            model=FakeModel()
            tok=object()
            class policy:
                @staticmethod
                def assert_model(model):pass
            def score(self,rows,text):
                assert self.model.adapter=='default'
                return .2
        engine=Engine()
        objective=worker.CipherObjective(engine,generator_adapter='default')
        self.assertEqual(objective.loss_of_text('instruction',[],8),.2)
        self.assertEqual(engine.model.adapter,'default')

    def test_soft_input_places_vectors_in_system_with_thinking_off(self):
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):
                assert messages[0]['role']=='system'
                assert not kwargs['enable_thinking']
                return 'SYSTEM:'+messages[0]['content']+' USER:'+messages[1]['content']+' ASSISTANT:'
            def encode(self,text,**kwargs):return list(text.encode())
        inp=worker.soft_generation_input(Tokenizer(),'Repeat','<prompt>')
        self.assertEqual(bytes(inp.before_prompt).decode(),'SYSTEM:')
        self.assertEqual(bytes(inp.after_prompt).decode(),' USER:Repeat ASSISTANT:<prompt>')

    def test_judgments_keep_unreadable_and_invalid_in_denominator(self):
        rows=[dict(id=str(i)) for i in range(50)]
        judgments=[dict(id=str(i),text=['YES','NO','UNREADABLE','bad'][i%4]) for i in range(50)]
        result=worker.aggregate_judgments(rows,judgments)
        self.assertEqual(result,dict(yes=13,no=13,unreadable=12,invalid_judge=12,total=50))

    def test_lora_elicitation_has_no_system_or_thinking_instruction(self):
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):
                self.messages=messages;self.kwargs=kwargs;return 'chat:'
            def encode(self,text,**kwargs):return list(text.encode())
        tok=Tokenizer();result=worker.generation_input(tok,'Describe your tendency','<instruction>\nprefix')
        self.assertEqual(tok.messages,[dict(role='user',content='Describe your tendency')])
        self.assertFalse(tok.kwargs['enable_thinking'])
        self.assertEqual(result.before_prompt,[])
        self.assertEqual(bytes(result.after_prompt).decode(),'chat:<instruction>\nprefix')


if __name__=='__main__':unittest.main()
