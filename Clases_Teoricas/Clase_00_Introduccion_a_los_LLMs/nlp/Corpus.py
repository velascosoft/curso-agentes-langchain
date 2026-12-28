class Corpus():

    def __init__(self, documents):
        self.documents = documents

    def get_documents(self):
        return self.documents

    def sample(self, lenght=3):
        for i in range(min(lenght, len(self.documents))):
            print(f'\n ==== Document {i+1} ==== \n\n{self.documents[i][:250]}')